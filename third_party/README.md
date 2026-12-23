# Code of other repositories

Two of the four models use code of other repositories. The code is not included in this repository. Download it from its authors and observe their terms.

## ResNet18-ERM

| Item | Value |
|---|---|
| Repository | https://github.com/ZhaoZhibin/UDTL (MIT license) |
| Commit | 6eefb28eb7ab142e4ca07b88073df579c5387f23 |
| File | `models/resnet18_1d.py`, saved as `third_party/udtl/resnet18_1d.py` |

The file is used without changes. The class `ResNet18` in `src/diffchannel/resnet18_erm.py` sets the stride of the first convolutional layer to 1, removes the max pooling and adds the last layer.

## DDDG

| Item | Value |
|---|---|
| Repository | https://github.com/GuoweiaaZhang/DDDG |
| Commit | 6f7d6fb589ea816a016cfd4c30df6f97b03e2687 |
| Files | `module.py`, `main.py` and `construct_loader.py`, saved in `third_party/dddg/` |

The repository has no license file at this commit. The changed files are therefore not distributed here, and step 6 does not run with the public files. The following changes are required.

`module.py`

1. The indentation of the docstring of the class `CNN` is corrected. The public file cannot be imported without this change.
2. The missing opening quotation marks of the docstring of `RandMix.forward` are added. The public file cannot be imported without this change.
3. `CNN` receives the argument `in_ch` (default 1), the number of input channels of the first convolutional layer.
4. `RandMix` receives the argument `in_ch` (default 1).
5. In `RandMix.forward`, the channels of an input with two channels pass through the same one-channel transformations one after the other. The two channels of a segment share the random style, and the noise is drawn separately for each channel.

`main.py`

1. The import of `load_data.py`, the parameter settings and the reading of the data at the top of the file are removed. The imports of `module.py` and `construct_loader.py` can remain because both files are in the same folder.
2. The training part becomes a function with the signature below. The networks are created outside the function.
3. The target-domain data loader and the test on the target domain after each epoch are removed. The function calls `epoch_end(epoch, ...)` at the end of each epoch instead, with the epoch counted from 0.
4. The number of the last epoch without the mask becomes the argument `mask_free_until`. The value 40 is that of the public code.
5. The calls for automatic mixed precision use the interface of current PyTorch versions.

```python
def train_loop(Train_X1, Train_Y1, Train_X2, Train_Y2, feature_extractor, projector, classifier, classifier_ad,
               classifier_all, masker, epoch, lr, weight_decay, tau, T1, BatchSize, mask_free_until, device, epoch_end)
```

The equations, the coefficients of the losses, the optimizers and the learning rates remain those of the public code. `construct_loader.py` is used without changes.

`src/diffchannel/dddg.py` provides the parts in which the public code used target-domain data. It extends the input to 1024 values, scales the augmented data to the range of the source training data, assigns the labels of the source domain to the augmented data and selects the model with the validation files of the source domain.
