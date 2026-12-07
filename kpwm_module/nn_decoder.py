import torch
torch.set_num_threads(4)
import torch.nn as nn
from torch.func import jacrev
from sklearn.model_selection import train_test_split
import torch.optim as optim


def train_decoder(model, x, y, num_epochs=200, learning_rate=0.05,
                  print_every=500, lr_decay=1e-4, lr_decay_step=100,
                  val_split=0.2, debug_mode=True):
    """Trains the given model to fit x -> y and returns the trained model."""
    x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=val_split, random_state=42)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=lr_decay_step, gamma=1 - lr_decay)

    if x_train.dim() > 2:
        x_train = x_train.reshape(-1, x_train.shape[-1])
        x_val = x_val.reshape(-1, x_val.shape[-1])
    if y_train.dim() > 2:
        y_train = y_train.reshape(-1, y_train.shape[-1])
        y_val = y_val.reshape(-1, y_val.shape[-1])

    for epoch in range(num_epochs):
        model.train()

        optimizer.zero_grad(set_to_none=True)

        predictions = model(x_train)

        loss_value = criterion(predictions, y_train)

        loss_value.backward()

        optimizer.step()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_predictions = model(x_val)
            val_loss_value = criterion(val_predictions, y_val)

        if (epoch + 1) % print_every == 0 and debug_mode:
            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss_value.item():.8f}, Val Loss: {val_loss_value.item():.8f}, Learning Rate: {scheduler.get_last_lr()[0]:.6f}")

        del predictions, val_predictions

    return model, loss_value, val_loss_value


class DecoderMLP(nn.Module):
    """A multi-layer perceptron (MLP) decoder model."""
    def __init__(self, input_dim, hidden_dims, output_dim):
        """Initializes the DecoderMLP."""
        super().__init__()
        layers = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, output_dim))
        self.decoder = nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass through the decoder."""
        return self.decoder(x)

    def get_forward_method(self):
        """Returns a bound method for the forward pass."""
        def forward_fn(x):
            return self.forward(x)
        return forward_fn

    def compute_jacobian(self):
        """Returns a bound method to compute the Jacobian."""
        def jacobian_fn(x):
            if not x.requires_grad:
                raise ValueError("Input tensor must have requires_grad=True for Jacobian computation.")
            jac_fn = jacrev(self.forward)
            jacobian = jac_fn(x)
            return jacobian.detach()
        return jacobian_fn
