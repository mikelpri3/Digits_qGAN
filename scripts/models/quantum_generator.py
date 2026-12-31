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
        learnable_input_scale=False,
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
        self.learnable_input_scale = learnable_input_scale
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
            "learnable_input_scale": self.learnable_input_scale,
        }

        if estimator is None:
            estimator = StatevectorEstimator()
        self._estimator = estimator

        if self.conditional:
            self.class_embedding = nn.Embedding(self.num_classes, self.class_embed_dim)
            cond_dim = self.class_embed_dim
        else:
            self.class_embedding = None
            cond_dim = 0

        if self.learnable_input_scale:
            scale_dim = self.latent_dim + cond_dim
            scale_shape = (
                (1, scale_dim)
                if self.weight_sharing
                else (self.num_patches, scale_dim)
            )
            self.input_scale = nn.Parameter(torch.ones(scale_shape))
        else:
            self.input_scale = None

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

    def _get_encoding_schedule(self, input_dim):
        """
        Maps each input feature to (gate_type, qubit).
        Both latent z and conditional class embeddings start with RY rotations
        so class conditioning is never lost as a global phase on |0>.
        """
        cond_dim = self.class_embed_dim if self.conditional else 0
        cond_end = self.latent_dim + cond_dim
        schedule = []
        for idx in range(input_dim):
            if idx < self.latent_dim:
                qubit = idx % self.num_qubits
                gate = "ry" if (idx // self.num_qubits) % 2 == 0 else "rz"
            elif idx < cond_end:
                rel_idx = idx - self.latent_dim
                qubit = rel_idx % self.num_qubits
                gate = "ry" if (rel_idx // self.num_qubits) % 2 == 0 else "rz"
            else:
                rel_idx = idx - cond_end
                qubit = rel_idx % self.num_qubits
                gate = "rz" if (rel_idx // self.num_qubits) % 2 == 0 else "ry"
            schedule.append((gate, qubit))
        return schedule

    def _build_patch_circuit(self, input_dim):
        """
        Builds a 4-qubit parameterized circuit with:
        1) Angle encoding (RY/RZ) for latent/conditional inputs
        2) Locality-preserving variational ansatz (RY/RZ + 2D grid entanglement)
        """
        qc = QuantumCircuit(self.num_qubits)
        input_params = ParameterVector("x", input_dim)

        # 1. Angle Encoding Layer
        schedule = self._get_encoding_schedule(input_dim)
        for param, (gate, qubit) in zip(input_params, schedule):
            if gate == "ry":
                qc.ry(param, qubit)
            else:
                qc.rz(param, qubit)

        # 2. Locality-Preserving Variational Ansatz on the 2x2 qubit grid
        nearest_neighbor_edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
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

        num_weight_params = (self.num_layers + 1) * self.num_qubits * 2
        weight_params = ParameterVector("theta", num_weight_params)
        w_idx = 0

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
            input_gradients=(self.conditional or self.learnable_input_scale),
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
    
    def _forward_batched_no_grad(self, z, labels=None):
        """
        Evaluates all batch_size * num_patches circuits in a single batched
        Estimator.run() call when autograd is disabled (used by SPSA and eval).
        """
        batch_size = z.size(0)

        if self.conditional:
            if labels is None:
                raise ValueError("Class labels must be provided when conditional=True.")
            class_emb = self.class_embedding(labels.long())
            base_input = torch.cat([z, class_emb], dim=1)
        else:
            base_input = z

        if self.weight_sharing:
            scaled_input = (
                base_input * self.input_scale
                if self.learnable_input_scale
                else base_input
            )
            expanded_input = scaled_input.unsqueeze(1).expand(-1, self.num_patches, -1)
            expanded_coords = self.patch_coords.unsqueeze(0).expand(batch_size, -1, -1)
            inputs_flat = (
                torch.cat([expanded_input, expanded_coords], dim=-1)
                .reshape(batch_size * self.num_patches, -1)
                .detach()
                .cpu()
                .numpy()
            )
            weights_flat = (
                self.shared_sub_generator.weight.unsqueeze(0)
                .expand(batch_size * self.num_patches, -1)
                .detach()
                .cpu()
                .numpy()
            )
            qnn = self.shared_sub_generator.neural_network
        else:
            inputs_patches = base_input.unsqueeze(1).expand(-1, self.num_patches, -1)
            if self.learnable_input_scale:
                inputs_patches = inputs_patches * self.input_scale.unsqueeze(0)
            inputs_flat = (
                inputs_patches.reshape(batch_size * self.num_patches, -1)
                .detach()
                .cpu()
                .numpy()
            )
            patch_weights = torch.stack(
                [sg.weight for sg in self.sub_generators], dim=0
            )
            weights_flat = (
                patch_weights.unsqueeze(0)
                .expand(batch_size, -1, -1)
                .reshape(batch_size * self.num_patches, -1)
                .detach()
                .cpu()
                .numpy()
            )
            qnn = self.sub_generators[0].neural_network

        params_all = np.concatenate([inputs_flat, weights_flat], axis=1)
        param_order = list(qnn.input_params) + list(qnn.weight_params)
        active_params = set(qnn.circuit.parameters)
        param_dict = {
            p: params_all[:, i]
            for i, p in enumerate(param_order)
            if p in active_params
        }
        obs_col = [[obs] for obs in qnn.observables]
        run_kwargs = (
            {"precision": float(self.default_precision)}
            if (self.default_precision is not None and self.default_precision > 0.0)
            else {}
        )

        job = self._estimator.run([(qnn.circuit, obs_col, param_dict)], **run_kwargs)
        evs = np.asarray(job.result()[0].data.evs, dtype=np.float32)  # (4, B * P)
        z_exp = torch.from_numpy(evs.T.copy()).to(device=z.device, dtype=z.dtype)
        patches = z_exp.view(batch_size, self.num_patches, self.patch_size, self.patch_size)
        images = reassemble_patches(patches, grid_shape=self.grid_shape)
        return images.unsqueeze(1)
    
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
            Generated images of shape (batch_size, 1, 8, 8) in [-1, 1].
        """
        batch_size = z.size(0)
        if not torch.is_grad_enabled():
            return self._forward_batched_no_grad(z, labels=labels)
        if self.conditional:
            if labels is None:
                raise ValueError("Class labels must be provided when conditional=True.")
            class_emb = self.class_embedding(labels.long())
            base_input = torch.cat([z, class_emb], dim=1)
        else:
            base_input = z

        if self.weight_sharing:
            scaled_input = (
                base_input * self.input_scale
                if self.learnable_input_scale
                else base_input
            )
            expanded_input = scaled_input.unsqueeze(1).expand(-1, self.num_patches, -1)
            expanded_coords = self.patch_coords.unsqueeze(0).expand(batch_size, -1, -1)
            sub_input = torch.cat([expanded_input, expanded_coords], dim=-1)
            flat_input = sub_input.reshape(batch_size * self.num_patches, -1)

            z_exp = self.shared_sub_generator(flat_input)
            patches = z_exp.view(
                batch_size, self.num_patches, self.patch_size, self.patch_size
            )
        else:
            patch_list = []
            for patch_idx, sub_gen in enumerate(self.sub_generators):
                sub_cond = (
                    base_input * self.input_scale[patch_idx]
                    if self.learnable_input_scale
                    else base_input
                )
                z_exp = sub_gen(sub_cond)
                patch_list.append(
                    z_exp.view(batch_size, self.patch_size, self.patch_size)
                )
            patches = torch.stack(patch_list, dim=1)

        images = reassemble_patches(patches, grid_shape=self.grid_shape)
        return images.unsqueeze(1)


class _PatchWeight(nn.Module):
    """Holds per-patch variational angles matching TorchConnector's state_dict keys."""

    def __init__(self, num_weights):
        super().__init__()
        weight_param = nn.Parameter(torch.empty(num_weights).uniform_(-1.0, 1.0))
        self.register_parameter("weight", weight_param)
        self._weights = weight_param


class TorchQuantumPatchGenerator(nn.Module):
    """
    Exact vectorized PyTorch statevector simulator for the 4-qubit Patch Generator.
    Mathematically equivalent to Qiskit StatevectorEstimator while supporting GPU
    parallelization across batches and patches with native PyTorch backpropagation.
    """

    supports_gpu = True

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
        learnable_input_scale=False,
    ):
        super().__init__()

        if patch_size != 2:
            raise ValueError("This 4-qubit patch generator requires patch_size=2.")

        self.latent_dim = latent_dim
        self.patch_size = patch_size
        self.grid_shape = tuple(grid_shape)
        self.num_qubits = patch_size * patch_size  # 4 qubits
        self.num_layers = num_layers
        self.entanglement = entanglement
        self.entangling_gate = entangling_gate
        self.weight_sharing = weight_sharing
        self.conditional = conditional
        self.num_classes = num_classes
        self.class_embed_dim = class_embed_dim
        self.learnable_input_scale = learnable_input_scale
        self.num_patches = self.grid_shape[0] * self.grid_shape[1]
        self._sample_circuit = None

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
            "learnable_input_scale": self.learnable_input_scale,
        }


        if self.conditional:
            self.class_embedding = nn.Embedding(self.num_classes, self.class_embed_dim)
            cond_dim = self.class_embed_dim
        else:
            self.class_embedding = None
            cond_dim = 0

        if self.learnable_input_scale:
            scale_dim = self.latent_dim + cond_dim
            scale_shape = (
                (1, scale_dim)
                if self.weight_sharing
                else (self.num_patches, scale_dim)
            )
            self.input_scale = nn.Parameter(torch.ones(scale_shape))
        else:
            self.input_scale = None

        num_weight_params = (self.num_layers + 1) * self.num_qubits * 2
        if self.weight_sharing:
            coords = QuantumPatchGenerator._build_patch_coordinates(self.grid_shape)
            self.register_buffer("patch_coords", coords)
            self.shared_sub_generator = _PatchWeight(num_weight_params)
        else:
            self.sub_generators = nn.ModuleList(
                [_PatchWeight(num_weight_params) for _ in range(self.num_patches)]
            )

        # Precompute Pauli-Z measurement matrix matching Qiskit qubit ordering (q0 = LSB)
        num_states = 1 << self.num_qubits
        z_signs = torch.empty((num_states, self.num_qubits), dtype=torch.float32)
        for state_idx in range(num_states):
            for q in range(self.num_qubits):
                z_signs[state_idx, q] = -1.0 if ((state_idx >> q) & 1) else 1.0
        self.register_buffer("z_signs", z_signs, persistent=False)

        # Precompute entangling gate permutations/signs matching Qiskit circuit
        nearest_neighbor_edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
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

        self._entangling_specs = []
        for edge_idx, (q_a, q_b) in enumerate(entangling_edges):
            buf_name = f"ent_op_{edge_idx}"
            if self.entangling_gate == "cx":
                perm = torch.tensor(
                    [
                        (i ^ (1 << q_b)) if ((i >> q_a) & 1) else i
                        for i in range(num_states)
                    ],
                    dtype=torch.long,
                )
                self.register_buffer(buf_name, perm, persistent=False)
                self._entangling_specs.append(("cx", buf_name))
            elif self.entangling_gate == "cz":
                signs = torch.tensor(
                    [
                        -1.0 if (((i >> q_a) & 1) and ((i >> q_b) & 1)) else 1.0
                        for i in range(num_states)
                    ],
                    dtype=torch.float32,
                )
                self.register_buffer(buf_name, signs, persistent=False)
                self._entangling_specs.append(("cz", buf_name))
            else:
                raise ValueError(
                    f"Unsupported entangling_gate '{self.entangling_gate}'. Use 'cx' or 'cz'."
                )
    _get_encoding_schedule = QuantumPatchGenerator._get_encoding_schedule
    
    @property
    def sample_circuit(self):
        """Lazily builds and returns the Qiskit QuantumCircuit for circuit inspection."""
        if self._sample_circuit is None:
            cond_dim = self.class_embed_dim if self.conditional else 0
            extra_dim = 2 if self.weight_sharing else 0
            total_input_dim = self.latent_dim + cond_dim + extra_dim
            qc, _, _ = QuantumPatchGenerator._build_patch_circuit(self, total_input_dim)
            self._sample_circuit = qc
        return self._sample_circuit

    @staticmethod
    def _apply_ry(state, qubit, theta):
        axis = 4 - qubit  # dims 1..4 correspond to (q3, q2, q1, q0)
        half = 0.5 * theta
        c = torch.cos(half).view(-1, 1, 1, 1)
        s = torch.sin(half).view(-1, 1, 1, 1)
        st = state.movedim(axis, -1)
        s0, s1 = st[..., 0], st[..., 1]
        new_st = torch.stack((c * s0 - s * s1, s * s0 + c * s1), dim=-1)
        return new_st.movedim(-1, axis)

    @staticmethod
    def _apply_rz(state, qubit, theta):
        axis = 4 - qubit
        half = 0.5 * theta
        phase0 = torch.complex(torch.cos(half), -torch.sin(half)).view(-1, 1, 1, 1)
        phase1 = phase0.conj()
        st = state.movedim(axis, -1)
        s0, s1 = st[..., 0], st[..., 1]
        new_st = torch.stack((phase0 * s0, phase1 * s1), dim=-1)
        return new_st.movedim(-1, axis)

    def _simulate_circuits(self, inputs_flat, weights_flat):
        n_circuits = inputs_flat.size(0)
        complex_dtype = (
            torch.complex128 if inputs_flat.dtype == torch.float64 else torch.complex64
        )
        state = torch.zeros(
            (n_circuits, 16), dtype=complex_dtype, device=inputs_flat.device
        )
        state[:, 0] = 1.0
        state = state.view(n_circuits, 2, 2, 2, 2)

        # 1. Angle Encoding Layer
        schedule = QuantumPatchGenerator._get_encoding_schedule(self, inputs_flat.size(1))
        for idx, (gate, qubit) in enumerate(schedule):
            angle = inputs_flat[:, idx]
            if gate == "ry":
                state = self._apply_ry(state, qubit, angle)
            else:
                state = self._apply_rz(state, qubit, angle)

        # 2. Locality-Preserving Variational Ansatz
        w_idx = 0
        for _ in range(self.num_layers):
            for q in range(self.num_qubits):
                state = self._apply_ry(state, q, weights_flat[:, w_idx])
                state = self._apply_rz(state, q, weights_flat[:, w_idx + 1])
                w_idx += 2

            if self._entangling_specs:
                state_flat = state.reshape(n_circuits, 16)
                for op_type, buf_name in self._entangling_specs:
                    op_tensor = getattr(self, buf_name)
                    if op_type == "cx":
                        state_flat = state_flat[:, op_tensor]
                    else:
                        state_flat = state_flat * op_tensor
                state = state_flat.view(n_circuits, 2, 2, 2, 2)

        # Final single-qubit rotation layer
        for q in range(self.num_qubits):
            state = self._apply_ry(state, q, weights_flat[:, w_idx])
            state = self._apply_rz(state, q, weights_flat[:, w_idx + 1])
            w_idx += 2

        probs = state.reshape(n_circuits, 16).abs().pow(2)
        return probs @ self.z_signs.to(probs.dtype)

    def forward(self, z, labels=None):
        batch_size = z.size(0)

        if self.conditional:
            if labels is None:
                raise ValueError("Class labels must be provided when conditional=True.")
            class_emb = self.class_embedding(labels.long())
            base_input = torch.cat([z, class_emb], dim=1)
        else:
            base_input = z

        if self.weight_sharing:
            scaled_input = (
                base_input * self.input_scale
                if self.learnable_input_scale
                else base_input
            )
            expanded_input = scaled_input.unsqueeze(1).expand(-1, self.num_patches, -1)
            expanded_coords = self.patch_coords.unsqueeze(0).expand(batch_size, -1, -1)
            inputs_flat = torch.cat([expanded_input, expanded_coords], dim=-1).reshape(
                batch_size * self.num_patches, -1
            )
            weights_flat = self.shared_sub_generator.weight.unsqueeze(0).expand(
                batch_size * self.num_patches, -1
            )
        else:
            inputs_patches = base_input.unsqueeze(1).expand(-1, self.num_patches, -1)
            if self.learnable_input_scale:
                inputs_patches = inputs_patches * self.input_scale.unsqueeze(0)
            inputs_flat = inputs_patches.reshape(batch_size * self.num_patches, -1)

            patch_weights = torch.stack(
                [sg.weight for sg in self.sub_generators], dim=0
            )
            weights_flat = patch_weights.unsqueeze(0).expand(batch_size, -1, -1).reshape(
                batch_size * self.num_patches, -1
            )

        z_exp = self._simulate_circuits(inputs_flat, weights_flat)
        patches = z_exp.view(batch_size, self.num_patches, self.patch_size, self.patch_size)
        images = reassemble_patches(patches, grid_shape=self.grid_shape)
        return images.unsqueeze(1)


def build_backend_from_config(backend_cfg):
    """
    Creates (estimator, pass_manager) from a YAML 'backend' section.
    Supports 'torch_statevector', 'statevector', 'aer_noisy', and 'fake_backend'.
    """
    if not backend_cfg or backend_cfg.get("type", "statevector") == "statevector":
        return StatevectorEstimator(), None

    backend_type = backend_cfg["type"]
    if backend_type == "torch_statevector":
        return "torch_statevector", None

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
            options["default_precision"] = float(1.0 / np.sqrt(shots))

        return AerEstimator(options=options), None

    if backend_type == "fake_backend":
        import qiskit_ibm_runtime.fake_provider as fake_provider
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit_aer.noise import NoiseModel
        from qiskit_aer.primitives import EstimatorV2 as AerEstimator

        backend_name = backend_cfg.get("name", "FakeManilaV2")
        if not hasattr(fake_provider, backend_name):
            raise ValueError(f"Unknown IBM fake backend '{backend_name}'.")

        fake_backend = getattr(fake_provider, backend_name)()
        pass_manager = generate_preset_pass_manager(
            optimization_level=1, backend=fake_backend
        )
        noise_model = NoiseModel.from_backend(fake_backend)

        options = {"backend_options": {"noise_model": noise_model}}
        shots = backend_cfg.get("shots")
        if shots is not None:
            options["default_precision"] = float(1.0 / np.sqrt(shots))

        return AerEstimator(options=options), pass_manager

    raise ValueError(f"Unsupported backend type '{backend_type}'.")


def build_estimator_from_config(backend_cfg):
    """Backward-compatible wrapper returning only the Estimator primitive."""
    estimator, _ = build_backend_from_config(backend_cfg)
    return estimator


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
    learnable_input_scale=False,
    estimator=None,
    default_precision=0.0,
    pass_manager=None,
):
    if estimator == "torch_statevector":
        return TorchQuantumPatchGenerator(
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
            learnable_input_scale=learnable_input_scale,
        )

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
        learnable_input_scale=learnable_input_scale,
        estimator=estimator,
        default_precision=default_precision,
        pass_manager=pass_manager,
    )