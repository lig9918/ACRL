import cv2
import numpy as np
import os
import glob


def calculate_hsv_stats(dataset_path):
    """
    计算指定目录下所有图像的 Hue(H) 和 Saturation(S) 的均值和方差。
    """
    # 支持的图像扩展名，可根据需要添加
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tif']
    image_files = []

    # 搜索目录下所有匹配的图像文件
    print(f"正在搜索文件夹: {dataset_path} ...")
    for ext in extensions:
        # 使用 os.path.join 确保路径在不同操作系统下的兼容性
        # glob.glob 用于匹配文件模式
        image_files.extend(glob.glob(os.path.join(dataset_path, ext)))
        # 同时也尝试匹配大写后缀 (如 .JPG)
        image_files.extend(glob.glob(os.path.join(dataset_path, ext.upper())))

    if not image_files:
        print("未找到图像文件，请检查路径是否正确。")
        return

    print(f"共找到 {len(image_files)} 张图像，开始处理...")

    # 初始化累计变量
    # 使用 float64 防止累加过程中的溢出
    sum_h = 0.0
    sum_s = 0.0
    sum_sq_h = 0.0
    sum_sq_s = 0.0
    total_pixels = 0

    for i, file_path in enumerate(image_files):
        # 读取图像
        img = cv2.imread(file_path)

        if img is None:
            print(f"警告: 无法读取文件 {file_path}，已跳过。")
            continue

        # 将 BGR 转换为 HSV
        # OpenCV 中 H 的范围是 [0, 179], S 的范围是 [0, 255], V 的范围是 [0, 255]
        hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # 提取 H 和 S 通道
        h = hsv_img[:, :, 0].flatten()
        s = hsv_img[:, :, 1].flatten()

        # 累计像素总数
        total_pixels += len(h)

        # 累计和 (用于计算均值)
        sum_h += np.sum(h)
        sum_s += np.sum(s)

        # 累计平方和 (用于计算方差)
        # 先转换为 float 避免平方后溢出 uint8
        sum_sq_h += np.sum(h.astype(np.float64) ** 2)
        sum_sq_s += np.sum(s.astype(np.float64) ** 2)

        # 打印进度
        if (i + 1) % 100 == 0:
            print(f"已处理 {i + 1}/{len(image_files)} 张图像...")

    if total_pixels == 0:
        print("有效像素总数为 0，无法计算。")
        return

    # 计算均值 Mean = Sum / N
    mean_h = sum_h / total_pixels
    mean_s = sum_s / total_pixels

    # 计算方差 Variance = E[X^2] - (E[X])^2
    var_h = (sum_sq_h / total_pixels) - (mean_h ** 2)
    var_h = np.sqrt(var_h)
    var_s = (sum_sq_s / total_pixels) - (mean_s ** 2)
    var_s = np.sqrt(var_s)

    # 打印结果
    print("=" * 40)
    print(f"计算完成 (处理图像数: {len(image_files)})")
    print(f"处理像素总数: {total_pixels}")
    print("-" * 40)
    print("色调 Hue (H) [OpenCV范围: 0-179]:")
    print(f"  均值 (Mean):     {mean_h:.4f}")
    print(f"  标准差 : {var_h:.4f}")
    print("-" * 40)
    print("饱和度 Saturation (S) [OpenCV范围: 0-255]:")
    print(f"  均值 (Mean):     {mean_s:.4f}")
    print(f"  标准差: {var_s:.4f}")
    print("=" * 40)


# ==========================================
# 请在下方修改为您数据集的实际文件夹路径
# ==========================================
# 示例: dataset_folder = 'C:/Users/YourName/Dataset/Images'
# 请注意路径中的斜杠方向，或者使用原始字符串 r'路径'

if __name__ == '__main__':
    # 将此处的路径替换为您的图片文件夹路径
    dataset_folder = '/opt/data/private/lg/USL-VI-ReID/SYSU-MM01/rgb_modify/bounding_box_train'

    if os.path.exists(dataset_folder):
        calculate_hsv_stats(dataset_folder)
    else:
        print(f"错误: 文件夹 '{dataset_folder}' 不存在。请修改代码中的 dataset_folder 变量。")