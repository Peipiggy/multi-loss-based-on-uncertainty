# loss/automatic_weighted_loss.py
import torch
import torch.nn as nn

# class AutomaticWeightedLoss(nn.Module):

#     def __init__(self, num_tasks: int, task_types=None):
#         super().__init__()
#         if task_types is None:
#             task_types = ['reg'] * num_tasks
#         assert len(task_types) == num_tasks, "task_types length must equal num_tasks"

#         self.num_tasks = num_tasks
#         self.task_types = task_types

#         # 可学习参数 log(sigma^2)
#         self.log_vars = nn.Parameter(torch.zeros(num_tasks, dtype=torch.float32))

#     def forward(self, *losses):
#         if len(losses) != self.num_tasks:
#             raise ValueError(
#                 f"Expected {self.num_tasks} losses, got {len(losses)}"
#             )

#         # 保证 total 是 tensor 而不是 Python float
#         total = torch.zeros(1, device=losses[0].device, dtype=losses[0].dtype)

#         for i, loss in enumerate(losses):
#             log_var = self.log_vars[i]

#             if self.task_types[i] == 'reg':
#                 precision = torch.exp(-log_var)        # exp(-log σ²)
#                 weighted = 0.5 * precision * loss + 0.5 * log_var

#             elif self.task_types[i] == 'cls':
#                 precision = torch.exp(-0.5 * log_var)  # exp(-log σ² / 2) = 1/σ
#                 weighted = precision * loss + 0.5 * log_var

#             else:
#                 raise ValueError("task_types must be 'reg' or 'cls'")

#             total = total + weighted

#         return total


class AutomaticWeightedLoss(nn.Module):
    """automatically weighted multi-task loss

    Params：
        num: int，the number of loss
        x: multi-task loss
    Examples：
        loss1=1
        loss2=2
        awl = AutomaticWeightedLoss(2)
        loss_sum = awl(loss1, loss2)
    """
    def __init__(self, num=2):
        super(AutomaticWeightedLoss, self).__init__()
        params = torch.ones(num, requires_grad=True)
        self.params = torch.nn.Parameter(params)

    def forward(self, *x):
        loss_sum = 0
        for i, loss in enumerate(x):
            loss_sum += 0.5 / (self.params[i] ** 2) * loss + torch.log(1 + self.params[i] ** 2)
        return loss_sum