# Polyp Segmentation

A self-contained PyTorch notebook comparing U-Net and SegNet for binary polyp segmentation on 1,000 Kvasir-SEG image/mask pairs.

[Open in Google Colab](https://colab.research.google.com/github/RobbenWijanathan/polyp-segmentation/blob/main/polyp_segmentation.ipynb)

## Run

1. Copy the repository's `dataset/` folder into `MyDrive/polyp-segmentation/`, preserving its structure. The notebook reads:

   ```text
   /content/drive/MyDrive/polyp-segmentation/dataset/Kvasir-SEG/Kvasir-SEG/images/
   /content/drive/MyDrive/polyp-segmentation/dataset/Kvasir-SEG/Kvasir-SEG/masks/
   ```

2. Open the notebook in Colab and select **Runtime > Change runtime type > GPU**.
3. Choose **Runtime > Run all** and authorize the Drive mount. Both models train from scratch; no additional dataset is downloaded. CPU is supported but slower.

## Pipeline

1. **Data audit:** pair filenames, check missing files and sizes, and inspect values across every original mask.
2. **EDA:** show four seeded image/mask/overlay samples and calculate dataset-wide pixel proportions.
3. **Preprocessing:** resize to 128×128, convert masks to background/polyp labels, split the data, normalize using training statistics, and apply paired training flips.
4. **Modelling:** train U-Net with feature-map skip connections and SegNet with pooling indices and max-unpooling; plot losses and validation IoU.
5. **Evaluation:** compare background and polyp IoU/Dice on the test set and show the same four images for both models.
6. **Analysis:** generate a measured comparison of polyp performance, parameter counts, training time, and low-scoring examples.

## Settings

| Setting | Both models |
|---|---|
| Split | Seed 42; 700 train / 150 validation / 150 test |
| Image resize | 128×128, bilinear |
| Mask processing | Nearest-neighbor resize; >127 becomes polyp (1), otherwise background (0) |
| Normalization | RGB mean/std from training images only; no mask normalization |
| Augmentation | Paired horizontal and vertical flips, training only |
| Training | 20 epochs, batch size 32, Adam, learning rate 0.001 |
| Loss | Two-class CrossEntropyLoss |
| Checkpoint selection | Highest validation polyp IoU |

The supplied 880/120 split lists are ignored in favor of the shared 70/15/15 split. Test metrics pool pixel counts over the entire test set, separately for each class. Epoch timing synchronizes CUDA and excludes validation and file writes.

## Outputs

Files are saved in `/content/drive/MyDrive/polyp-segmentation/outputs/`:

| Files | Contents |
|---|---|
| `unet_best.pt`, `segnet_best.pt` | Best model weights |
| `unet_history.csv`, `segnet_history.csv` | Epoch losses, validation polyp IoU, and training times |
| `comparison.csv` | Test IoU/Dice, parameters, timing, and best epochs |
| `per_image_metrics.csv` | Individual test scores and error types |
| `experiment.json` | Settings, audit, split filenames, and normalization statistics |

Local validation covered all 1,000 pairs and short CPU training/checkpoint tests for both models. Full 20-epoch results are generated when the notebook runs in Colab; no winning model is assumed in advance.
