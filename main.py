import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import cv2

# ==================== 任务2.1 ====================
print("="*50)
print("任务2.1:广播、最大值与标准差")

# 创建5x5随机数组（整数0-100）
np.random.seed(42)  # 固定种子以便复现
rand_arr = np.random.randint(0, 100, size=(5, 5))
print("原始数组：\n", rand_arr)

# 创建5x1列向量（随机整数0-10）
col_vector = np.random.randint(0, 10, size=(5, 1))
print("列向量：\n", col_vector)

# 广播相加：加到每一列
broadcasted = rand_arr + col_vector
print("广播相加后：\n", broadcasted)

# 每行的最大值
row_max = np.max(broadcasted, axis=1)
print("每行最大值：", row_max)

# 每行的标准差
row_std = np.std(broadcasted, axis=1)
print("每行标准差：", row_std)

# ==================== 任务2.2 ====================
print("\n" + "="*50)
print("任务2.2:三维数组索引与变换")

# 给定数组
data = np.array([
    [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
    [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]],
    [[13.0, 14.0], [15.0, 16.0], [17.0, 18.0]],
    [[19.0, 20.0], [21.0, 22.0], [23.0, 24.0]]
])
print("原始数组形状：", data.shape)

# (1) 提取第一个样本的所有特征值
first_sample = data[0, :, :]  # 或 data[0]
print("(1) 第一个样本的所有特征值：\n", first_sample)

# (2) 提取第二个样本的第一个特征的所有值
second_sample_first_feature = data[1, 0, :]  # 两个值
print("(2) 第二个样本的第一个特征的所有值：", second_sample_first_feature)

# (3) 提取特征的前两组值
# 特征的前两组值：所有样本的前两个特征（即特征0和特征1）
first_two_features = data[:, :2, :]  # 形状 (4,2,2)
print("(3) 所有样本的前两个特征：\n", first_two_features)

# (4) 提取所有样本的所有特征的第二个值
second_value = data[:, :, 1]  # 形状 (4,3)
print("(4) 所有样本的所有特征的第二个值：\n", second_value)

# (5) 将这个数组变成 3×8 的二维数组，计算其中每个最小维度内数据的和
# 原始形状 (4,3,2) -> 新形状 (3,8)
# 注意：reshape的顺序需要保证最小维度（即最后维度）的数据相邻
# 使用order='C'（默认）按行优先展开
reshaped = data.reshape(3, 8)  # 4*3*2=24 -> 3*8=24
print("(5) 重塑为 (3,8) 的数组：\n", reshaped)

# 计算每个最小维度内数据的和：这里“最小维度内”可能指原始数组最后一个维度（两个值）的和
# 原始数组中每个最小单元是两个数，它们的和可以通过对最后一个维度求和得到
# 但在重塑后的数组中，这些和可能分散在不同位置。更直接的方法是在原始数组上对最后一个维度求和
sum_last_dim = np.sum(data, axis=-1)  # 形状 (4,3)
print("每个最小维度（两个值）的和（原始结构）：\n", sum_last_dim)

# ==================== 任务2.3 ====================
print("\n" + "="*50)
print("任务2.3:数组连接、分割与二叉树排序")

a = np.array([[1, 5], [9, 4]])
b = np.array([[2, 6], [4, 8]])
print("a:\n", a)
print("b:\n", b)

# (1) 垂直连接
c = np.vstack((a, b))  # 或 np.concatenate((a, b), axis=0)
print("(1) 垂直连接后 c:\n", c)

# (2) 水平分割为 d 和 e，d取前两列，e取后两列
# c的形状为(4,2)，水平分割成两列：d取第0列，e取第1列？但要求d取前两列，e取后两列，但c只有两列，所以d为第一列，e为第二列
d = c[:, 0:1]  # 取第一列，保持二维形状(4,1)
e = c[:, 1:2]  # 取第二列
print("(2) d (第一列):\n", d)
print("    e (第二列):\n", e)

# (3) 将c展平为f，用二叉树排序从小到大排列
f = c.flatten()
print("(3) 展平后 f:", f)

# 实现二叉树排序（二叉搜索树）
class TreeNode:
    def __init__(self, val):
        self.val = val
        self.left = None
        self.right = None

def insert(root, val):
    if root is None:
        return TreeNode(val)
    if val < root.val:
        root.left = insert(root.left, val)
    else:
        root.right = insert(root.right, val)
    return root

def inorder(root, result):
    if root:
        inorder(root.left, result)
        result.append(root.val)
        inorder(root.right, result)

# 构建BST
root = None
for num in f:
    root = insert(root, num)
sorted_f = []
inorder(root, sorted_f)
print("二叉树排序后结果:", sorted_f)



# ==================== 任务2.4 ====================
print("\n" + "="*50)
print("任务2.4:图像二值化与频率统计")

def binarize_and_count(image, threshold=128):
    """
    将图像二值化(0和255),并统计每个像素值的出现次数。
    返回二值化图像和频率字典。
    """
    binary = np.where(image >= threshold, 255, 0).astype(np.uint8)
    unique, counts = np.unique(binary, return_counts=True)
    freq = dict(zip(unique, counts))
    return binary, freq

# 生成100x100随机灰度图像（0-255）
gray_img = np.random.randint(0, 256, size=(100, 100), dtype=np.uint8)
print("原始灰度图像形状:", gray_img.shape)
print("原始像素值范围:", gray_img.min(), "-", gray_img.max())

# 二值化
binary_img, freq = binarize_and_count(gray_img, threshold=128)
print("二值化后像素值频率:")
for val, count in freq.items():
    print(f"  像素值 {val}: {count} 次")

# 可选：使用opencv显示图像（需安装opencv-python）
try:
    cv2.imshow("Original", gray_img)
    cv2.imshow("Binary", binary_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
except Exception as e:
    print("opencv显示不可用(可能无GUI环境):", e)

# ==================== 任务3.1 ====================
print("\n" + "="*50)
print("任务3.1:PIL图像处理")

# 请将'your_image.jpg'替换为实际图像路径，或使用以下代码生成一张测试图像
image_path = "your_image.jpg"  # 修改此处
try:
    # 尝试打开图像
    img = Image.open(image_path)
except FileNotFoundError:
    print("未找到图像文件，生成一张测试图像代替。")
    # 生成一张白色背景的测试图像
    img = Image.new('RGB', (600, 400), color='white')
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 550, 350], outline='blue', width=5)
    draw.text((200, 180), "Test Image", fill='black')
    # 保存临时文件
    img.save("test_image.jpg")
    img = Image.open("test_image.jpg")
    image_path = "test_image.jpg"

# 显示原始图像
img.show()

# 在图像上画红色框（假设框的左上角(50,50)，右下角(350,350)）
draw = ImageDraw.Draw(img)
draw.rectangle([50, 50, 350, 350], outline='red', width=3)

# 缩放到400x400
img_resized = img.resize((400, 400), Image.Resampling.LANCZOS)

# 保存并显示结果
output_path = "result_with_redbox.jpg"
img_resized.save(output_path)
print(f"处理后的图像已保存至: {output_path}")
img_resized.show()

# ==================== 任务3.2 ====================
print("\n" + "="*50)
print("任务3.2:销售额折线图")

months = ['1月', '2月', '3月', '4月', '5月', '6月',
          '7月', '8月', '9月', '10月', '11月', '12月']
sales = [2000, 2500, 3000, 3500, 4000, 4500,
         5000, 5500, 6000, 6500, 7000, 7500]

plt.figure(figsize=(10, 6))
plt.plot(months, sales, marker='o', linestyle='-', color='b', linewidth=2)
plt.title('月度销售额变化', fontsize=16)
plt.xlabel('月份', fontsize=12)
plt.ylabel('销售额（元）', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('sales_linechart.png')
plt.show()
print("折线图已保存为 sales_linechart.png")



