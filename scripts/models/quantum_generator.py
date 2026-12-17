import numpy as np
import torch
import torch.nn as nn

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.neural_networks import EstimatorQNN

from data_pipeline.patch_splitting import reassemble_patches


class QuantumPatchGenerator(nn.Module):
    """
    Hybrid Quantum-Classical Patch Generator.
    Uses 4-qubit angle-encoded sub-circuits (1 qubit per pixel in each 2x2 patch)
    with single-qubit Pauli-Z expectation readouts, reassembled into an 8x8 image.
    """
    def __init__(
        self,
        latent_dim=4,
        patch_size=2,
        grid_shape=(4, 4),
        num_layers=2,
        entanglement="2d_grid",
        entangling_gate="cx",
        weight_sharing=False,
        conditional=False,
        num_classes=2,
        class_embed_dim=2,
        estimator=None,
        default_precision=0.0,   
        pass_manager=None,       
    ):

        super().__init__()

        if patch_size != 2:
            raise ValueError("This 4-qubit patch generator requires patch_size=2.")

        self.latent_dim = latent_dim
        self.patch_size = patch_size
        self.grid_shape = tuple(grid_shape)
        self.num_qubits = patch_size * patch_size  # 4 qubits per 2x2 patch
        self.num_layers = num_layers
        self.entanglement = entanglement
        self.entangling_gate = entangling_gate
        self.weight_sharing = weight_sharing
        self.conditional = conditional
        self.num_classes = num_classes
        self.class_embed_dim = class_embed_dim
        self.num_patches = self.grid_shape[0] * self.grid_shape[1]
        self.default_precision = default_precision
        self.pass_manager = pass_manager

        self.config = {
            "latent_dim": self.latent_dim,
            "patch_size": self.patch_size,
            "grid_shape": list(self.grid_shape),
            "num_layers": self.num_layers,
            "entanglement": self.entanglement,
            "entangling_gate": self.entangling_gate,
            "weight_sharing": self.weight_sharing,
            "conditional": self.conditional,
            "num_classes": self.num_classes,
            "class_embed_dim": self.class_embed_dim,
        }

        if estimator is None:
            estimator = StatevectorEstimator()

        if self.conditional:
            self.class_embedding = nn.Embedding(self.num_classes, self.class_embed_dim)
            cond_dim = self.class_embed_dim
        else:
            self.class_embedding = None
            cond_dim = 0

        if self.weight_sharing:
            coords = self._build_patch_coordinates(self.grid_shape)
            self.register_buffer("patch_coords", coords)
            total_input_dim = self.latent_dim + cond_dim + 2
            qnn, circuit = self._build_patch_qnn(total_input_dim, estimator, pass_manager)
            self.shared_sub_generator = TorchConnector(qnn)
            self.sample_circuit = circuit
        else:
            total_input_dim = self.latent_dim + cond_dim
            sub_generators = []
            sample_circuit = None
            for _ in range(self.num_patches):
                qnn, circuit = self._build_patch_qnn(total_input_dim, estimator, pass_manager)
                sub_generators.append(TorchConnector(qnn))
                if sample_circuit is None:
                    sample_circuit = circuit
            self.sub_generators = nn.ModuleList(sub_generators)
            self.sample_circuit = sample_circuit

    def _build_patch_circuit(self, input_dim):
        """
        Builds a 4-qubit parameterized circuit with:
        1) Angle encoding (RY/RZ) for latent/conditional inputs
        2) Locality-preserving variational ansatz (RY/RZ + 2D grid entanglement)
        """
        qc = QuantumCircuit(self.num_qubits)
        input_params = ParameterVector("x", input_dim)

        # 1. Angle Encoding Layer (RY first, then RZ, cycling across the 4 qubits)
        for idx, param in enumerate(input_params):
            qubit = idx % self.num_qubits
            layer_type = (idx // self.num_qubits) % 2
            if layer_type == 0:
                qc.ry(param, qubit)
            else:
                qc.rz(param, qubit)

        # 2. Locality-Preserving Variational Ansatz on the 2x2 qubit grid:
        #    q0 (top-left)    -- q1 (top-right)
        #    |                   |
        #    q2 (bottom-left) -- q3 (bottom-right)
        nearest_neighbor_edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
        num_weight_params = (self.num_layers + 1) * self.num_qubits * 2
        weight_params = ParameterVector("theta", num_weight_params)
        w_idx = 0

        for _ in range(self.num_layers):
            for q in range(self.num_qubits):
                qc.ry(weight_params[w_idx], q)
                qc.rz(weight_params[w_idx + 1], q)
                w_idx += 2

            if self.entanglement in ("2d_grid", "ring"):
                entangling_edges = nearest_neighbor_edges
            elif self.entanglement == "full":
                entangling_edges = [
                (i, j)
                for i in range(self.num_qubits)
                for j in range(i + 1, self.num_qubits)
                ]
            elif self.entanglement == "none":
                entangling_edges = []
            else:
                raise ValueError(
                    f"Unsupported entanglement '{self.entanglement}'. "
                    "Use '2d_grid', 'ring', 'full', or 'none'."
                )

            for _ in range(self.num_layers):
                for q in range(self.num_qubits):
                    qc.ry(weight_params[w_idx], q)
                    qc.rz(weight_params[w_idx + 1], q)
                    w_idx += 2

                for q_a, q_b in entangling_edges:
                    if self.entangling_gate == "cx":
                        qc.cx(q_a, q_b)
                    elif self.entangling_gate == "cz":
                        qc.cz(q_a, q_b)
                    else:
                        raise ValueError(
                            f"Unsupported entangling_gate '{self.entangling_gate}'. Use 'cx' or 'cz'."
                        )

        # Final single-qubit rotation layer so all entangling gates affect Pauli-Z readouts
        for q in range(self.num_qubits):
            qc.ry(weight_params[w_idx], q)
            qc.rz(weight_params[w_idx + 1], q)
            w_idx += 2

        return qc, list(input_params), list(weight_params)

    def _build_patch_qnn(self, input_dim, estimator, pass_manager=None):
        """Wraps the 4-qubit circuit into an EstimatorQNN with per-qubit Pauli-Z observables."""
        qc, input_params, weight_params = self._build_patch_circuit(input_dim)

        observables = [
            SparsePauliOp.from_list(
                [("I" * (self.num_qubits - 1 - q) + "Z" + "I" * q, 1.0)]
            )
            for q in range(self.num_qubits)
        ]

        qnn = EstimatorQNN(
            circuit=qc,
            estimator=estimator,
            observables=observables,
            input_params=input_params,
            weight_params=weight_params,
            input_gradients=True,
            default_precision=self.default_precision,
            pass_manager=pass_manager,
        )
        return qnn, qc

    @staticmethod
    def _build_patch_coordinates(grid_shape):
        """Creates normalized (row, col) patch coordinates scaled to [-pi/2, pi/2]."""
        grid_rows, grid_cols = grid_shape
        row_coords = (
            torch.linspace(-np.pi / 2, np.pi / 2, steps=grid_rows)
            if grid_rows > 1
            else torch.zeros(1)
        )
        col_coords = (
            torch.linspace(-np.pi / 2, np.pi / 2, steps=grid_cols)
            if grid_cols > 1
            else torch.zeros(1)
        )
        grid_r, grid_c = torch.meshgrid(row_coords, col_coords, indexing="ij")
        return torch.stack([grid_r.reshape(-1), grid_c.reshape(-1)], dim=1)

    def forward(self, z, labels=None):
        """
        Generates a batch of 8x8 grayscale images from latent noise z.

        Parameters:
        -----------
        z : torch.Tensor
            Latent noise tensor of shape (batch_size, latent_dim).
        labels : torch.Tensor, optional
            Integer class labels of shape (batch_size,) when conditional=True.

        Returns:
        --------
        torch.Tensor
            Generated images of shape (batch_size, 1, 8, 8) in [0, 1].
        """
        batch_size = z.size(0)

        if self.conditional:
            if labels is None:
                raise ValueError("Class labels must be provided when conditional=True.")
            class_emb = self.class_embedding(labels.long())
            cond_input = torch.cat([z, class_emb], dim=1)
        else:
            cond_input = z

        if self.weight_sharing:
            expanded_input = cond_input.unsqueeze(1).expand(-1, self.num_patches, -1)
            expanded_coords = self.patch_coords.unsqueeze(0).expand(batch_size, -1, -1)
            sub_input = torch.cat([expanded_input, expanded_coords], dim=-1)
            flat_input = sub_input.reshape(batch_size * self.num_patches, -1)

            z_exp = self.shared_sub_generator(flat_input)
            # Map Pauli-Z expectation values from [-1, 1] to [0, 1]
            patches = ((z_exp + 1.0) * 0.5).view(
                batch_size, self.num_patches, self.patch_size, self.patch_size
            )
        else:
            patch_list = []
            for sub_gen in self.sub_generators:
                z_exp = sub_gen(cond_input)
                patch_pixels = (z_exp + 1.0) * 0.5
                patch_list.append(
                    patch_pixels.view(batch_size, self.patch_size, self.patch_size)
                )
            patches = torch.stack(patch_list, dim=1)

        images = reassemble_patches(patches, grid_shape=self.grid_shape)
        return images.unsqueeze(1)

def build_estimator_from_config(backend_cfg):
    """Creates a Qiskit Estimator primitive from a YAML 'backend' section."""
    if not backend_cfg or backend_cfg.get("type", "statevector") == "statevector":
        return StatevectorEstimator()

    backend_type = backend_cfg["type"]
    if backend_type == "aer_noisy":
        from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
        from qiskit_aer.primitives import EstimatorV2 as AerEstimator

        noise_cfg = backend_cfg.get("noise", {})
        p2 = float(noise_cfg.get("two_qubit_depolarizing", 0.0))
        p_ro = float(noise_cfg.get("readout_error", 0.0))

        noise_model = NoiseModel()
        if p2 > 0.0:
            noise_model.add_all_qubit_quantum_error(
                depolarizing_error(p2, 2), ["cx", "cz"]
            )
        if p_ro > 0.0:
            ro_err = ReadoutError([[1.0 - p_ro, p_ro], [p_ro, 1.0 - p_ro]])
            noise_model.add_all_qubit_readout_error(ro_err)

        options = {"backend_options": {"noise_model": noise_model}}
        shots = backend_cfg.get("shots")
        if shots is not None:
            options["default_precision"] = 1.0 / np.sqrt(shots)

        return AerEstimator(options=options)

    raise ValueError(f"Unsupported backend type '{backend_type}'.")

def create_quantum_generator(
    latent_dim=4,
    patch_size=2,
    grid_shape=(4, 4),
    num_layers=2,
    entanglement="2d_grid",
    entangling_gate="cx",
    weight_sharing=False,
    conditional=False,
    num_classes=2,
    class_embed_dim=2,
    estimator=None,
    default_precision=0.0,
    pass_manager=None,
):
    return QuantumPatchGenerator(
        latent_dim=latent_dim,
        patch_size=patch_size,
        grid_shape=grid_shape,
        num_layers=num_layers,
        entanglement=entanglement,
        entangling_gate=entangling_gate,
        weight_sharing=weight_sharing,
        conditional=conditional,
        num_classes=num_classes,
        class_embed_dim=class_embed_dim,
        estimator=estimator,
        default_precision=default_precision,
        pass_manager=pass_manager,
    )