![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/85298a3fa8a74bdda850bab57e315c01.png)
如何使用YOLOv8训练电梯电动车检测数据集，并编写一个完整的Python脚本来执行这些步骤。我们将从数据集准备、模型训练、模型测试以及前端界面开发等方面进行详细介绍。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/320ace08b45b47b299e49eaee085708e.png)

### 1. 数据集准备![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6be81e3f1d084cb9990109c430f099af.png)


确保你的数据集已经按照YOLO格式标注，并且数据集结构如下：

```
electric_bike_dataset/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
└── data.yaml
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/676b448d417747fc90b91a5b07bea93a.png)

#### 数据配置文件 (`data.yaml`)

创建一个`data.yaml`文件，用于配置数据集：

```yaml
train: ./electric_bike_dataset/images/train
val: ./electric_bike_dataset/images/val
test: ./electric_bike_dataset/images/test

nc: 1  # 类别数量（1类）
names: ['electric_bike']  # 类别名称
```

### 2. 训练模型

使用以下命令训练YOLOv8模型：

```bash
python train.py --data ./electric_bike_dataset/data.yaml --img 640 --batch 16 --epochs 100 --name yolov8_electric_bike --weights yolov8n.pt
```

### 3. 训练代码

为了更好地管理和跟踪训练过程，我们可以编写一个简单的Python脚本来执行训练：

```python
import os

def train_yolo():
    # 检查YOLOv8是否已经安装
    try:
        from ultralytics import YOLO
    except ImportError:
        print("YOLOv8 not found. Installing...")
        os.system("pip install ultralytics")
        from ultralytics import YOLO

    # 检查数据集路径
    data_path = './electric_bike_dataset/data.yaml'
    if not os.path.exists(data_path):
        print(f"Data configuration file {data_path} not found.")
        return

    # 检查权重文件路径
    weights_path = 'yolov8n.pt'
    if not os.path.exists(weights_path):
        print(f"Weights file {weights_path} not found.")
        return

    # 训练模型
    model = YOLO(weights_path)
    model.train(data=data_path, imgsz=640, batch=16, epochs=100, name='yolov8_electric_bike')

if __name__ == "__main__":
    train_yolo()
```

### 4. PyQt5前端界面

接下来，我们将使用PyQt5创建一个简单的前端界面，用于显示实时检测结果，并支持模型替换。

#### PyQt5界面代码

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget, QPushButton, QFileDialog
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
import cv2
from ultralytics import YOLO

class ElectricBikeDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Electric Bike Detection System")
        self.setGeometry(100, 100, 800, 600)

        self.central_widget = QWidget(self)
        self.setCentralWidget(self.central_widget)

        self.layout = QVBoxLayout(self.central_widget)

        self.image_label = QLabel(self)
        self.layout.addWidget(self.image_label)

        self.load_button = QPushButton("Load Image", self)
        self.load_button.clicked.connect(self.load_image)
        self.layout.addWidget(self.load_button)

        self.detect_button = QPushButton("Detect", self)
        self.detect_button.clicked.connect(self.detect_defects)
        self.layout.addWidget(self.detect_button)

        self.model_button = QPushButton("Load Model", self)
        self.model_button.clicked.connect(self.load_model)
        self.layout.addWidget(self.model_button)

        self.model = None

    def load_image(self):
        file_dialog = QFileDialog()
        file_dialog.setFileMode(QFileDialog.ExistingFile)
        if file_dialog.exec_():
            file_name = file_dialog.selectedFiles()[0]
            self.image = cv2.imread(file_name)
            self.update_image()

    def update_image(self):
        if self.image is not None:
            height, width, channel = self.image.shape
            bytes_per_line = 3 * width
            q_image = QImage(self.image.data, width, height, bytes_per_line, QImage.Format_BGR888)
            self.image_label.setPixmap(QPixmap.fromImage(q_image))

    def load_model(self):
        file_dialog = QFileDialog()
        file_dialog.setFileMode(QFileDialog.ExistingFile)
        if file_dialog.exec_():
            file_name = file_dialog.selectedFiles()[0]
            self.model = YOLO(file_name)
            print(f"Loaded model: {file_name}")

    def detect_defects(self):
        if self.image is not None and self.model is not None:
            results = self.model(self.image)
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    label = box.cls[0].item()
                    confidence = box.conf[0].item()

                    # 绘制边界框
                    cv2.rectangle(self.image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(self.image, f"{self.model.names[int(label)]}: {confidence:.2f}", (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            self.update_image()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ElectricBikeDetectionApp()
    window.show()
    sys.exit(app.exec_())
```

### 总结

通过上述步骤，你可以使用YOLOv8训练电梯电动车检测模型，并使用PyQt5创建一个简单的前端界面来显示实时检测结果。该界面支持用户加载自定义模型，从而实现检测目标的自定义。确保数据集结构正确，标注文件格式正确，并且路径配置正确。如果有任何具体问题或需要进一步的帮助，请随时告诉我！

## ***如何不适用界面可以进行如下操作！***
如果不使用PyQt5界面，你可以直接通过命令行或编写一个简单的Python脚本来加载模型并对图像或视频进行推理和检测。以下是详细的步骤和代码示例。

### 1. 数据集准备

确保你的数据集已经按照YOLO格式标注，并且数据集结构如下：

```
electric_bike_dataset/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
└── data.yaml
```

#### 数据配置文件 (`data.yaml`)

创建一个`data.yaml`文件，用于配置数据集：

```yaml
train: ./electric_bike_dataset/images/train
val: ./electric_bike_dataset/images/val
test: ./electric_bike_dataset/images/test

nc: 1  # 类别数量（1类）
names: ['electric_bike']  # 类别名称
```

### 2. 训练模型

使用以下命令训练YOLOv8模型：

```bash
python train.py --data ./electric_bike_dataset/data.yaml --img 640 --batch 16 --epochs 100 --name yolov8_electric_bike --weights yolov8n.pt
```

### 3. 推理代码

为了直接进行推理，我们可以编写一个简单的Python脚本。这个脚本将加载训练好的模型，并对指定的图像或视频进行检测。

#### 推理代码 (单张图片)

```python
import cv2
from ultralytics import YOLO

def detect_electric_bike(image_path, model):
    # 加载图像
    image = cv2.imread(image_path)

    # 进行检测
    results = model(image)

    # 获取检测结果并绘制边界框
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            label = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            # 绘制边界框
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, f"Electric Bike: {confidence:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # 显示结果
    cv2.imshow('Detection Results', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 模型路径
    model_path = 'runs/train/yolov8_electric_bike/weights/best.pt'
    
    # 加载模型
    model = YOLO(model_path)
    
    # 示例图像路径
    image_path = 'path/to/image.jpg'
    
    # 运行检测
    detect_electric_bike(image_path, model)
```

#### 推理代码 (视频)

如果你有一个视频文件并且希望对其进行实时检测，可以使用以下代码：

```python
import cv2
from ultralytics import YOLO

def detect_electric_bike_video(video_path, model, output_path=None):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error opening video file")
        return

    # 初始化视频写入对象（如果需要保存输出）
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_path, fourcc, 20.0, (int(cap.get(3)), int(cap.get(4))))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 进行检测
        results = model(frame)

        # 获取检测结果并绘制边界框
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                label = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                # 绘制边界框
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Electric Bike: {confidence:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # 显示结果
        cv2.imshow('Detection Results', frame)

        # 写入帧到输出视频（如果需要保存输出）
        if output_path:
            out.write(frame)

        # 按下q键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if output_path:
        out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 模型路径
    model_path = 'runs/train/yolov8_electric_bike/weights/best.pt'
    
    # 加载模型
    model = YOLO(model_path)
    
    # 示例视频路径
    video_path = 'path/to/video.mp4'
    
    # 输出视频路径（可选）
    output_path = 'path/to/output_video.avi'
    
    # 运行检测
    detect_electric_bike_video(video_path, model, output_path)
```

### 总结

通过上述步骤，你可以使用YOLOv8训练电梯电动车检测模型，并编写简单的Python脚本对图像或视频进行推理和检测。这种方式不需要图形用户界面，所有操作都可以通过命令行或脚本完成。

