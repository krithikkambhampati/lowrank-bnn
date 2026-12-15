"""Everything about knowledge distillation lives here (Hinton et al., "Distilling the Knowledge in a Neural Network").

A frozen, trained full-precision model (the teacher) runs on every training batch next to the model we train
(the student). The student learns from the labels and from the teacher's full output distribution:

    loss = (1 - alpha) * CE(student, labels)  +  alpha * T^2 * KL( softmax(teacher / T) || softmax(student / T) )

  T     : temperature; > 1 softens both distributions so the small probabilities ("looks a bit like a dog") count
  T^2   : keeps the gradient size of the KL term independent of T (standard)
  alpha : how much the teacher counts versus the labels
"""
import torch
import torch.nn.functional as F

from model import ResNet18


def load_teacher(path, num_classes, device):
    """Load a full-precision, full-rank ResNet-18 checkpoint (train.py --save) as a frozen teacher."""
    teacher = ResNet18(num_classes=num_classes).to(device)
    teacher.load_state_dict(torch.load(path, map_location=device))
    teacher.eval()  # BatchNorm uses its running stats; never switched back to train mode
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


def kd_loss(student_logits, teacher_logits, labels, criterion, alpha, temp):
    """Distillation loss; `criterion` is the normal label loss (cross-entropy, maybe with label smoothing)."""
    label_loss = criterion(student_logits, labels)
    teacher_loss = F.kl_div(
        F.log_softmax(student_logits / temp, dim=1),
        F.softmax(teacher_logits / temp, dim=1),
        reduction="batchmean",
    ) * temp * temp
    return (1 - alpha) * label_loss + alpha * teacher_loss
