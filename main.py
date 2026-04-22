import os

import matplotlib.pyplot as plt

from gradient_descent import run_training


def save_loss_plot(losses: list[float], output_path: str) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(losses, color="teal", linewidth=2)
    plt.title("Gradient Descent: Error vs Iterations")
    plt.xlabel("Iterations")
    plt.ylabel("Mean Squared Error")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    results = run_training()
    plot_path = os.path.join(os.path.dirname(__file__), "error_vs_iterations.png")
    save_loss_plot(results["losses"], plot_path)

    print("Gradient Descent for Minimum Error in AI Models")
    print("-" * 50)
    print("Problem: Predict house price from house size")
    print(f"Learned weight: {results['weight']:.4f}")
    print(f"Learned bias: {results['bias']:.4f}")
    print(f"Initial loss: {results['initial_loss']:.4f}")
    print(f"Final loss: {results['final_loss']:.4f}")
    print(
        f"Predicted price for {results['sample_size']:.0f} sq ft house: "
        f"{results['predicted_price']:.2f}"
    )
    print(f"Loss plot saved to: {plot_path}")


if __name__ == "__main__":
    main()

