
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms

# -----------------------------------------------------------------
# 1. ĐỊNH NGHĨA CÁC PHÉP BIẾN ĐỔI (TRANSFORMS)
#   Kiểm tra các giá trị resize, crop, normalize 
# -----------------------------------------------------------------
# Transforms cho tập huấn luyện (có Data Augmentation)
TRAIN_TRANSFORMS = transforms.Compose([
    # Kích thước ảnh đầu vào, ResNet50 thường dùng 224x224
    transforms.Resize(256), 
    transforms.RandomResizedCrop(224),
    
    # Các kỹ thuật tăng cường dữ liệu (Data Augmentation)
    transforms.RandomHorizontalFlip(),
    # transforms.RandomRotation(10), # Có thể thêm nếu nhóm bạn dùng
    
    transforms.ToTensor(),
    
    # Chuẩn hóa (Normalize) theo giá trị trung bình và độ lệch chuẩn của ImageNet
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Transforms cho tập kiểm tra/đánh giá (chỉ Resize và Normalize)
EVAL_TRANSFORMS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# -----------------------------------------------------------------
# 2. HÀM TẠO DATA LOADERS
# -----------------------------------------------------------------
def get_data_loaders(data_root_path, batch_size=32):
    """
    Tạo và trả về DataLoaders cho tập huấn luyện và tập validation.

    Args:
        data_root_path (str): Đường dẫn đến thư mục chứa các thư mục 'train', 'val', 'test'.
        batch_size (int): Kích thước batch.

    Returns:
        tuple: (train_loader, val_loader, class_names)
    """
    
    # Tạo Dataset 
    print("Đang tải dữ liệu...")
    train_dataset = ImageFolder(root=f'{data_root_path}/train', transform=TRAIN_TRANSFORMS)
    val_dataset = ImageFolder(root=f'{data_root_path}/val', transform=EVAL_TRANSFORMS)
    
    # Tạo DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Lấy tên các lớp (ví dụ: 'khỏe mạnh', 'không khỏe mạnh')
    class_names = train_dataset.classes
    
    print(f"Hoàn thành. Số lượng lớp: {len(class_names)}")
    
    return train_loader, val_loader, class_names
