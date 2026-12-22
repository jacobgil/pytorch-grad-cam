import torch
class ActivationsAndGradients:
    """ Class for extracting activations and
    registering gradients from targetted intermediate layers """

    def __init__(self, model, target_layers, reshape_transform, detach=True):
        self.model = model
        self.gradients = []
        # The layer that every item of self.gradients belongs to.
        self.gradient_layers = []
        self.activations = []
        self.reshape_transform = reshape_transform
        self.detach = detach
        self.handles = []
        for target_layer in target_layers:
            self.handles.append(
                target_layer.register_forward_hook(self.save_activation))
            # Because of https://github.com/pytorch/pytorch/issues/61519,
            # we don't use backward hook to record gradients.
            self.handles.append(
                target_layer.register_forward_hook(self.save_gradient))

    def save_activation(self, module, input, output):
        activation = output
        if self.detach:
            if self.reshape_transform is not None:
                activation = self.reshape_transform(activation)
            self.activations.append(activation.cpu().detach())
        else:
            self.activations.append(activation)

    def save_gradient(self, module, input, output):
        if not hasattr(output, "requires_grad") or not output.requires_grad:
            # You can only register hooks on tensor requires grad.
            return

        # Gradients are computed in reverse order
        def _store_grad(grad):
            if self.detach:
                if self.reshape_transform is not None:
                    grad = self.reshape_transform(grad)
                self.gradients = [grad.cpu().detach()] + self.gradients
            else:
                self.gradients = [grad] + self.gradients
            self.gradient_layers = [module] + self.gradient_layers

        output.register_hook(_store_grad)

    def __call__(self, x):
        self.gradients = []
        self.gradient_layers = []
        self.activations = []
        return self.model(x)

    def clear(self):
        # Explicitly detach tensors from the autograd graph
        for a in self.activations:
            if isinstance(a, torch.Tensor):
                a.detach_()
        for g in self.gradients:
            if isinstance(g, torch.Tensor):
                g.detach_()
    
        self.activations.clear()
        self.gradients.clear()
        self.gradient_layers.clear()

    def release(self):
        self.clear()
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
