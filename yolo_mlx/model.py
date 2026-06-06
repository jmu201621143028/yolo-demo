import mlx.core as mx
import mlx.nn as nn


class ConvBNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm(out_channels)

    def __call__(self, x):
        return nn.silu(self.bn(self.conv(x)))


class TinyYolo(nn.Module):
    def __init__(self, num_classes: int = 80):
        super().__init__()
        self.num_classes = num_classes
        self.stem = ConvBNAct(3, 24, stride=2)
        self.block1 = ConvBNAct(24, 48, stride=2)
        self.block2 = ConvBNAct(48, 96, stride=2)
        self.block3 = ConvBNAct(96, 160, stride=2)
        self.block4 = ConvBNAct(160, 224, stride=2)
        self.neck = ConvBNAct(224, 224, stride=1)
        self.head = nn.Conv2d(224, 5 + num_classes, kernel_size=1)

    def __call__(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.neck(x)
        return self.head(x)


def detection_loss(pred, target):
    box_pred = mx.sigmoid(pred[..., 0:4])
    obj_logits = pred[..., 4]
    cls_logits = pred[..., 5:]

    box_target = target[..., 0:4]
    obj_target = target[..., 4]
    cls_target = target[..., 5:]

    obj_mask = obj_target[..., None]
    box_loss = mx.sum(mx.square(box_pred - box_target) * obj_mask) / (mx.sum(obj_mask) + 1.0)
    obj_loss = binary_cross_entropy_with_logits(obj_logits, obj_target)
    cls_loss = mx.sum(binary_cross_entropy_with_logits(cls_logits, cls_target) * obj_mask) / (mx.sum(obj_mask) + 1.0)
    return 5.0 * box_loss + obj_loss + cls_loss


def binary_cross_entropy_with_logits(logits, targets):
    max_val = mx.maximum(logits, 0)
    return mx.mean(max_val - logits * targets + mx.log(1 + mx.exp(-mx.abs(logits))))

