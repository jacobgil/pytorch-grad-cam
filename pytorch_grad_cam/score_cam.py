import torch
import tqdm
from pytorch_grad_cam.base_cam import BaseCAM


class ScoreCAM(BaseCAM):
    def __init__(
            self,
            model,
            target_layers,
            reshape_transform=None):
        super(ScoreCAM, self).__init__(model,
                                       target_layers,
                                       reshape_transform=reshape_transform,
                                       uses_gradients=False)

    def get_cam_weights(self,
                        input_tensor,
                        target_layer,
                        targets,
                        activations,
                        grads):
        with torch.no_grad():
            activation_tensor = torch.from_numpy(activations).to(self.device)
            # 1D signals, 2D images and 3D volumes.
            mode = {3: "linear", 4: "bilinear", 5: "trilinear"}[activation_tensor.ndim]
            upsampled = torch.nn.functional.interpolate(
                activation_tensor,
                size=input_tensor.shape[2:],
                mode=mode,
                align_corners=True,
            )

            dims = tuple(range(2, upsampled.ndim))
            maxs = upsampled.amax(dim=dims, keepdim=True)
            mins = upsampled.amin(dim=dims, keepdim=True)
            upsampled = (upsampled - mins) / (maxs - mins + 1e-8)

            input_tensors = input_tensor[:, None] * upsampled[:, :, None]

            if hasattr(self, "batch_size"):
                BATCH_SIZE = self.batch_size
            else:
                BATCH_SIZE = 16

            scores = []
            for target, tensor in zip(targets, input_tensors):
                for i in tqdm.tqdm(range(0, tensor.size(0), BATCH_SIZE)):
                    batch = tensor[i: i + BATCH_SIZE, :]
                    outputs = [target(o).cpu().item()
                               for o in self.model(batch)]
                    scores.extend(outputs)
            scores = torch.Tensor(scores)
            scores = scores.view(activations.shape[0], activations.shape[1])
            weights = torch.nn.Softmax(dim=-1)(scores).numpy()
            return weights
