from __future__ import annotations

import torch


def action_value_model(input_dim: int, action_dim: int,
                       hidden_size: int = 256) -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.Linear(input_dim, hidden_size), torch.nn.ReLU(),
        torch.nn.Linear(hidden_size, hidden_size), torch.nn.ReLU(),
        torch.nn.Linear(hidden_size, action_dim),
    )


class ActionValueReplay:
    def __init__(self, input_dim: int, capacity: int = 200_000,
                 validation_capacity: int = 20_000) -> None:
        self.input_dim = input_dim
        self.capacity = capacity
        self.validation_capacity = validation_capacity
        self.train_inputs = torch.empty((capacity, input_dim), dtype=torch.float32)
        self.train_actions = torch.empty(capacity, dtype=torch.long)
        self.train_values = torch.empty(capacity, dtype=torch.float32)
        self.validation_inputs = torch.empty((validation_capacity, input_dim), dtype=torch.float32)
        self.validation_actions = torch.empty(validation_capacity, dtype=torch.long)
        self.validation_values = torch.empty(validation_capacity, dtype=torch.float32)
        self.train_size = self.validation_size = 0
        self.train_cursor = self.validation_cursor = 0
        self.random = torch.Generator().manual_seed(913)

    def add(self, records: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
            *, validation: bool) -> None:
        if not records:
            return
        inputs = torch.cat([item[0] for item in records]).float()
        actions = torch.cat([item[1] for item in records]).long()
        values = torch.cat([item[2] for item in records]).float()
        valid = torch.isfinite(values) & torch.isfinite(inputs).all(dim=1)
        inputs, actions, values = inputs[valid], actions[valid], values[valid]
        prefix = "validation" if validation else "train"
        capacity = getattr(self, f"{prefix}_capacity") if validation else self.capacity
        if len(values) > capacity:
            inputs, actions, values = inputs[-capacity:], actions[-capacity:], values[-capacity:]
        cursor = getattr(self, f"{prefix}_cursor")
        positions = (torch.arange(len(values)) + cursor) % capacity
        getattr(self, f"{prefix}_inputs")[positions] = inputs
        getattr(self, f"{prefix}_actions")[positions] = actions
        getattr(self, f"{prefix}_values")[positions] = values
        setattr(self, f"{prefix}_cursor", (cursor + len(values)) % capacity)
        setattr(self, f"{prefix}_size", min(capacity, getattr(self, f"{prefix}_size") + len(values)))

    def state_dict(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "capacity": self.capacity,
            "validation_capacity": self.validation_capacity,
            "train_size": self.train_size,
            "validation_size": self.validation_size,
            "train_cursor": self.train_cursor,
            "validation_cursor": self.validation_cursor,
            "random_state": self.random.get_state(),
            "train_inputs": self.train_inputs[:self.train_size].clone(),
            "train_actions": self.train_actions[:self.train_size].clone(),
            "train_values": self.train_values[:self.train_size].clone(),
            "validation_inputs": self.validation_inputs[:self.validation_size].clone(),
            "validation_actions": self.validation_actions[:self.validation_size].clone(),
            "validation_values": self.validation_values[:self.validation_size].clone(),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "ActionValueReplay":
        replay = cls(state["input_dim"], state["capacity"], state["validation_capacity"])
        for prefix in ("train", "validation"):
            size = state[f"{prefix}_size"]
            setattr(replay, f"{prefix}_size", size)
            setattr(replay, f"{prefix}_cursor", state[f"{prefix}_cursor"])
            for field in ("inputs", "actions", "values"):
                getattr(replay, f"{prefix}_{field}")[:size] = state[f"{prefix}_{field}"]
        replay.random.set_state(state["random_state"])
        return replay


class ActionValueFitter:
    def __init__(self, input_dim: int, action_dim: int, device: str = "cuda",
                 hidden_size: int = 256) -> None:
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.device = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            self.model = action_value_model(input_dim, action_dim, hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.ready = False

    def fit(self, replay: ActionValueReplay, *, steps: int = 200,
            batch_size: int = 1024) -> dict:
        if replay.train_size < batch_size or replay.validation_size < 256:
            return {"ready": False, "train_rows": replay.train_size,
                    "validation_rows": replay.validation_size}
        self.model.train()
        losses = []
        for _ in range(steps):
            ids = torch.randint(replay.train_size, (batch_size,), generator=replay.random)
            inputs = replay.train_inputs.index_select(0, ids).to(self.device)
            actions = replay.train_actions.index_select(0, ids).to(self.device)
            values = replay.train_values.index_select(0, ids).to(self.device)
            prediction = self.model(inputs).gather(1, actions[:, None]).squeeze(1)
            loss = torch.mean((prediction - values) ** 2)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            losses.append(float(loss.detach()))
        self.model.eval()
        squared_error = zero_squared_error = 0.0
        with torch.inference_mode():
            for start in range(0, replay.validation_size, 4096):
                end = min(start + 4096, replay.validation_size)
                inputs = replay.validation_inputs[start:end].to(self.device)
                actions = replay.validation_actions[start:end].to(self.device)
                values = replay.validation_values[start:end].to(self.device)
                prediction = self.model(inputs).gather(1, actions[:, None]).squeeze(1)
                squared_error += float(((prediction - values) ** 2).sum())
                zero_squared_error += float((values ** 2).sum())
        model_mse = squared_error / replay.validation_size
        zero_mse = zero_squared_error / replay.validation_size
        self.ready = bool(torch.isfinite(torch.tensor(model_mse)) and model_mse < 0.95 * zero_mse)
        return {
            "ready": self.ready, "train_rows": replay.train_size,
            "validation_rows": replay.validation_size,
            "train_loss": sum(losses) / len(losses),
            "validation_mse": model_mse, "zero_validation_mse": zero_mse,
        }

    def state_dict(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "ready": self.ready,
            "hidden_size": self.hidden_size,
        }

    def load_state_dict(self, state: dict) -> None:
        if state.get("hidden_size", 256) != self.hidden_size:
            raise ValueError("Q hidden size differs from saved fitter state")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.ready = bool(state["ready"])

    def save_inference(self, path) -> None:
        torch.save({"state_dict": self.model.state_dict(),
                    "input_dim": self.input_dim,
                    "action_dim": self.action_dim,
                    "hidden_size": self.hidden_size}, path)
