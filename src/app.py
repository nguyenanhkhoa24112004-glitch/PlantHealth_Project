
import streamlit as st
from PIL import Image
import torch
import torchvision.transforms as transforms
import io

# Import hàm load_trained_model từ file model_training
from model_training import load_trained_model

# -----------------------------------------------------------------
# 1. THIẾT LẬP CẤU HÌNH VÀ TẢI MODEL
# -----------------------------------------------------------------
st.set_page_config(page_title="Plant Health Classifier", layout="wide")

# ĐIỀU CHỈNH ĐƯỜNG DẪN NÀY ĐỂ TRỎ ĐÚNG TỚI FILE .pth CỦA BẠN
MODEL_PATH = '../ResnetModel_PlantHealthy (1).pth' 
NUM_CLASSES = 2 # Giả định là 2 lớp: 'khỏe mạnh' và 'không khỏe mạnh'
CLASS_NAMES = ['khỏe mạnh', 'không khỏe mạnh'] # ĐIỀU CHỈNH NẾU CẦN

# Load Model
@st.cache_resource 
def setup_model():
    # Sử dụng hàm load_trained_model từ model_training.py
    model = load_trained_model(MODEL_PATH, NUM_CLASSES)
    return model

model = setup_model()

# Định nghĩa Transforms cho ảnh đầu vào (giống như EVAL_TRANSFORMS trong preprocessing.py)
input_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# -----------------------------------------------------------------
# 2. HÀM DỰ ĐOÁN
# -----------------------------------------------------------------
def predict_image(image, model, class_names):
    if model is None:
        return "Lỗi tải mô hình", 0.0, 0
        
    image_tensor = input_transform(image).unsqueeze(0)
    
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        confidence, predicted_class_idx = torch.max(probabilities, 0)
        
    predicted_label = class_names[predicted_class_idx.item()]
    confidence_score = confidence.item() * 100
    
    return predicted_label, confidence_score, predicted_class_idx.item()

# -----------------------------------------------------------------
# 3. GIAO DIỆN WEB (STREAMLIT UI)
# -----------------------------------------------------------------

st.title("🌱 HỆ THỐNG PHÂN LOẠI SỨC KHỎE CÂY TRỒNG (PlantHealth Classifier)")
st.markdown("---")

uploaded_file = st.file_uploader("Tải lên hình ảnh cây trồng để phân tích", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Hiển thị ảnh
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Ảnh đã tải lên', use_column_width=True)
    
    # Chạy dự đoán
    label, confidence, class_idx = predict_image(image, model, CLASS_NAMES)
    
    st.markdown("### KẾT QUẢ DỰ ĐOÁN")
    
    if label != "Lỗi tải mô hình":
        st.write(f"**Phân loại:** {label}")
        st.write(f"**Độ tin cậy:** {confidence:.2f}%")
        
        # LOGIC GỢI Ý GIẢI PHÁP 
        if label == "không khỏe mạnh":
            st.warning("⚠️ **Cảnh báo:** Rau/Cây có dấu hiệu bị bệnh hoặc stress!")
            st.markdown(
                """
                ### Gợi ý giải pháp:
                - **Kiểm tra sâu bệnh:** Tìm kiếm các dấu hiệu của sâu, rệp, hoặc nấm mốc.
                - **Tưới nước:** Đảm bảo cây được cung cấp đủ nước, tránh úng hoặc khô hạn.
                - **Dinh dưỡng:** Cân nhắc bổ sung phân bón hữu cơ hoặc vi lượng.
                - **Ánh sáng:** Đảm bảo cây nhận đủ ánh sáng mặt trời cần thiết.
                """
            )
        else:
            st.balloons()
            st.success("✅ **Tuyệt vời!** Cây trồng của bạn đang phát triển khỏe mạnh. Hãy tiếp tục chăm sóc tốt nhé!")
    else:
        st.error("Rất tiếc, đã có lỗi xảy ra trong quá trình dự đoán. Vui lòng kiểm tra lại file mô hình.")
