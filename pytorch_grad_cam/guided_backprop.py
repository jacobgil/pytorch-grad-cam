import torch
from torch.autograd import Function


class GuidedBackpropReLU(Function):
    @staticmethod
    def forward(self, input_img):
        positive_mask = (input_img > 0).type_as(input_img)
        output = torch.addcmul(
            torch.zeros(
                input_img.size()).type_as(input_img),
            input_img,
            positive_mask)
        self.save_for_backward(input_img, output)
        return output

    @staticmethod
    def backward(self, grad_output):
        input_img, output = self.saved_tensors
        grad_input = None

        positive_mask_1 = (input_img > 0).type_as(grad_output)
        positive_mask_2 = (grad_output > 0).type_as(grad_output)
        grad_input = torch.addcmul(
            torch.zeros(
                input_img.size()).type_as(input_img),
            torch.addcmul(
                torch.zeros(
                    input_img.size()).type_as(input_img),
                grad_output,
                positive_mask_1),
            positive_mask_2)
        return grad_input


class GuidedBackpropReLUasModule(torch.nn.Module):
    def __init__(self):
        super(GuidedBackpropReLUasModule, self).__init__()

    def forward(self, input_img):
        return GuidedBackpropReLU.apply(input_img)


class GuidedBackpropReLUModel:
    def __init__(self, model, device=None):
        self.model = model
        self.model.eval()
        if device is None:
            self.device = next(self.model.parameters()).device
        else:
            self.device = torch.device(device)
            self.model = self.model.to(self.device)

    def forward(self, input_img):
        return self.model(input_img)

    def recursive_replace_relu_with_guidedrelu(self, module_top):
        for idx, module in module_top._modules.items():
            self.recursive_replace_relu_with_guidedrelu(module)
            if module.__class__.__name__ == 'ReLU':
                module_top._modules[idx] = GuidedBackpropReLU.apply

    def recursive_replace_guidedrelu_with_relu(self, module_top):
        try:
            for idx, module in module_top._modules.items():
                self.recursive_replace_guidedrelu_with_relu(module)
                if module == GuidedBackpropReLU.apply:
                    module_top._modules[idx] = torch.nn.ReLU()
        except Exception:
            pass

    def __call__(self, input_img, target_category=None):
        originals = []
        guided_relu = GuidedBackpropReLUasModule()
        try:
            for parent in self.model.modules():
                # named_children() skips duplicate references to a shared ReLU.
                for name, layer in parent._modules.items():
                    if isinstance(layer, torch.nn.ReLU):
                        originals.append((parent, name, layer))
                        parent._modules[name] = guided_relu
            return self._guided_backprop(input_img, target_category)
        finally:
            for parent, name, layer in originals:
                parent._modules[name] = layer

    def _guided_backprop(self, input_img, target_category):
        input_img = input_img.to(self.device).detach().requires_grad_(True)

        output = self.forward(input_img)

        batch_size = output.size(0)
        if target_category is None:
            target_category = output.argmax(dim=-1)
        else:
            target_category = torch.as_tensor(
                target_category, device=output.device).expand(batch_size)

        loss = output[torch.arange(batch_size, device=output.device),
                      target_category].sum()
        grads = torch.autograd.grad(loss, input_img)[0]

        output = grads.cpu().numpy().transpose((0, 2, 3, 1))
        if batch_size == 1:
            output = output[0]

        return output
