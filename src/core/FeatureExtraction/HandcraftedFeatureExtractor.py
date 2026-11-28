import cv2
import numpy as np
from numpy.typing import NDArray
import skimage

from src.core.FeatureExtraction.IFeatureExtractor import IFeatureExtractor


class HandcraftedFeatureExtractor(IFeatureExtractor):

    def __init__(self, k: int) -> None:
        IFeatureExtractor.__init__(self, k)

    def feature_extraction(self, x: NDArray) -> NDArray | None:
        """
        Computes hog features and extracts the first k
        @input x: vector of elements, where each element is flattened
        """
        K, W, H, _ = np.shape(x)
        hsv = (lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2HSV))
        hsv_images = np.stack([hsv(img) for img in x], axis=0)

        gray = (lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2GRAY))
        gray_images = np.stack([gray(img) for img in x], axis=0)

        features = self._hog_features(gray_images)
        mean, std_dev, skew = self._patch_color_moments(
            hsv_images,
        )

        """
        pc_features = self.PCA(features, key="HOG")
        first_color_moments = self._first_color_moment(hsv_images)
        second_color_moments = self._second_color_moment(
            hsv_images,
            first_color_moments
        )
        second_color_moments[second_color_moments[:, 0] == 0] = 1
        third_color_moments = self._third_color_moment(
            hsv_images,
            first_color_moments,
            second_color_moments
        )
        gabor_filters = self._gabor_features(gray_images)
        gabor_filters = np.reshape(gabor_filters, (K, 2 * W ** 2))
        sobel_features = self._sobel_features(gray_images)
        """

        return np.concatenate(
            [
                features,
                mean,
                std_dev,
                skew,
                # first_color_moments,
                # second_color_moments,
                # third_color_moments,
                # gabor_filters,
                # sobel_features
            ],
            axis=1
        )

    def _sobel_features(self, x: NDArray) -> NDArray:
        sobel_x = np.stack(
            [cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3) for img in x],
            axis=0
        )
        sobel_y = np.stack(
            [cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3) for img in x],
            axis=0
        )

        flat_x = sobel_x.reshape(len(x), -1)
        flat_y = sobel_y.reshape(len(x), -1)
        return np.concatenate([flat_x, flat_y], axis=1)

    def _gabor_features(self, x: NDArray) -> NDArray:
        return np.stack(
            [skimage.filters.gabor(
                image,
                0.5,
                theta=0,
                bandwidth=1,
                sigma_x=None,
                sigma_y=None,
                n_stds=3,
                offset=0,
                mode='reflect',
                cval=0
            ) for image in x],
            axis=0
        )

    def _patch_color_moments(
        self,
        hsv_images: NDArray,
        grid_y: int = 2,
        grid_x: int = 2,
    ) -> tuple[NDArray, NDArray, NDArray]:
        k, h, w, c = hsv_images.shape
        ph, pw = h // grid_y, w // grid_x
        cropped = hsv_images[:, : grid_y * ph, : grid_x * pw, :]

        patches = (
            cropped.reshape(k, grid_y, ph, grid_x, pw, c)
            .transpose(0, 1, 3, 2, 4, 5)
        )

        mean = np.mean(patches, axis=(3, 4))
        centered = patches - mean[:, :, :, None, None, :]
        std = np.sqrt(np.mean(centered ** 2, axis=(3, 4)))

        safe_std = np.where(std == 0, 1.0, std)
        skew = np.cbrt(np.mean(centered ** 3, axis=(3, 4))) / safe_std

        return (
            mean.reshape(k, -1),
            std.reshape(k, -1),
            skew.reshape(k, -1),
        )

    def _first_color_moment(self, x: NDArray) -> NDArray:
        return np.mean(x, axis=(1, 2))

    def _second_color_moment(
            self,
            x: NDArray,
            first_color_moments: NDArray
    ) -> NDArray:
        """
        So the first_color_moments are K x C
            K-no of samples
            C - mean per channel

        So for variance, we need to also somehow collapse
        those N x N internal axes to compute this
        """

        means = first_color_moments[:, None, None, :]
        squared_variance = (x - means) ** 2
        return np.sqrt(np.mean(squared_variance, axis=(1, 2)))

    def _third_color_moment(
            self,
            x: NDArray,
            first_color_moments: NDArray,
            second_color_moments: NDArray
    ) -> NDArray:
        means = first_color_moments[:, None, None, :]
        cubed_variance = (x - means) ** 3
        cbrt_variance = np.cbrt(np.mean(cubed_variance, axis=(1, 2)))
        return np.divide(cbrt_variance, second_color_moments)

    def _hog_features(self, x: NDArray) -> NDArray:
        """
        Extract hog features from the input array
        """
        features = [self._hog_descriptor(vec) for vec in x]
        return np.array(features)

    def _hog_descriptor(self, x: NDArray) -> NDArray:
        h, w = np.shape(x)
        cell_size = 8
        n_cells_y = h // cell_size
        n_cells_x = w // cell_size
        gray = x[:n_cells_y * 8, :n_cells_x * 8].astype(np.float32) / 255.0

        patches = gray.reshape(
            n_cells_y, 8,
            n_cells_x, 8
        ).transpose(0, 2, 1, 3)

        histograms = np.zeros((n_cells_y, n_cells_x, 9))

        for i in range(n_cells_y):
            for j in range(n_cells_x):
                patch = patches[i, j]
                gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=1)
                gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=1)
                mag, angle = cv2.cartToPolar(
                    gx, gy, angleInDegrees=True
                )
                angle %= 180
                histograms[i, j] = self._histogram_of_gradients(
                    mag, angle
                )

        descriptor = []
        for i in range(n_cells_y - 1):
            for j in range(n_cells_x - 1):
                block = histograms[i:i+2, j:j+2, :]
                block = block.flatten()
                eps = 1e-5
                block /= np.sqrt(np.sum(block ** 2) + eps ** 2)
                block = np.clip(block, 0, 0.2)
                block /= np.sqrt(np.sum(block ** 2) + eps ** 2)
                descriptor.append(block)

        return np.concatenate(descriptor)

    def _histogram_of_gradients(
        self,
        mag: NDArray,
        angle: NDArray
    ) -> NDArray:
        """
        Compute orientation histogram for an 8x8 cell.
        """

        bins = np.zeros(9, dtype=np.float32)
        bin_width = 180 / 9

        bin_indices = angle / bin_width

        lower_bins = np.floor(bin_indices).astype(int) % 9
        upper_bins = (lower_bins + 1) % 9

        weights = bin_indices - np.floor(bin_indices)

        np.add.at(bins, lower_bins, mag * (1 - weights))
        np.add.at(bins, upper_bins, mag * weights)

        return bins
