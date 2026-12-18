import matplotlib.pyplot as plt
from PIL import Image
import glob
import os

def plot_loss_curve(tensorboard_log_dir="/kaggle/working/logs"):
    from tensorboard.backend.event_processing import event_accumulator
    event_files = glob.glob(f"{tensorboard_log_dir}/**/events.out.tfevents.*", recursive=True)
    if not event_files:
        print("Khong tim thay log — kiem tra lai duong dan logging_dir.")
        return
    ea = event_accumulator.EventAccumulator(event_files[0])
    ea.Reload()
    loss_tag = [t for t in ea.Tags()["scalars"] if "loss" in t.lower()][0]
    events = ea.Scalars(loss_tag)
    steps = [e.step for e in events]
    values = [e.value for e in events]
    plt.figure(figsize=(8, 4))
    plt.plot(steps, values, linewidth=1)
    plt.xlabel("Buoc huan luyen (step)")
    plt.ylabel("Loss")
    plt.title("Duong cong Loss khi huan luyen LoRA")
    plt.grid(alpha=0.3)
    plt.savefig("/kaggle/working/loss_curve.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Da luu loss_curve.png")


def plot_comparison_grid(samples_dir="/kaggle/working/samples", n_prompts=3):
    fig, axes = plt.subplots(2, n_prompts, figsize=(4 * n_prompts, 8))
    for i in range(n_prompts):
        base_img = Image.open(f"{samples_dir}/base_{i}.png")
        lora_img = Image.open(f"{samples_dir}/lora_{i}.png")
        axes[0, i].imshow(base_img)
        axes[0, i].set_title(f"Base model — prompt {i+1}")
        axes[0, i].axis("off")
        axes[1, i].imshow(lora_img)
        axes[1, i].set_title(f"Base + LoRA — prompt {i+1}")
        axes[1, i].axis("off")
    plt.tight_layout()
    plt.savefig("/kaggle/working/comparison_grid.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Da luu comparison_grid.png.")

if __name__ == "__main__":
    plot_loss_curve()
    plot_comparison_grid()

