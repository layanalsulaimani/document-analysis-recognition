"""Train the digit CNN on MNIST and report accuracy on the 10,000 test images."""
import json

import cv2
import numpy as np
import torch

import digits


def augment(batch):
    """Small random rotation, scale and shift so photos of real writing work better."""
    out = []
    for image in batch:
        matrix = cv2.getRotationMatrix2D((14, 14), np.random.uniform(-12, 12),
                                         np.random.uniform(0.85, 1.15))
        matrix[:, 2] += np.random.uniform(-2, 2, 2)
        out.append(cv2.warpAffine(image, matrix, (28, 28)))
    return np.stack(out)


def main(epochs=6):
    torch.manual_seed(0)
    np.random.seed(0)
    images, labels = digits.load_mnist("data/mnist/mnist-train.parquet")
    test_images, test_labels = digits.load_mnist("data/mnist/mnist-test.parquet")
    model = digits.DigitCNN()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.StepLR(optimiser, step_size=2, gamma=0.4)
    for epoch in range(epochs):
        model.train()
        order = np.random.permutation(len(images))
        for start in range(0, len(order), 128):
            index = order[start:start + 128]
            x = torch.from_numpy(augment(images[index]).astype(np.float32) / 255).unsqueeze(1)
            loss = torch.nn.functional.cross_entropy(model(x), torch.from_numpy(labels[index]))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        schedule.step()
        model.eval()
        predicted, _ = digits.classify(model, test_images)
        accuracy = float((predicted == test_labels).mean())
        print(f"epoch {epoch + 1}: test accuracy {accuracy:.4f}", flush=True)
    torch.save(model.state_dict(), "models/digit_cnn.pt")
    confusion = np.zeros((10, 10), int)
    np.add.at(confusion, (test_labels, predicted), 1)
    with open("models/digit_results.json", "w") as f:
        json.dump({"test_accuracy": accuracy, "test_images": len(test_labels),
                   "confusion": confusion.tolist()}, f)


if __name__ == "__main__":
    main()
