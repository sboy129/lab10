import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt #Nap thu vien matplotlib va de ngan gon la plt de ve 4 anh cung 1 luc khi hien ket qua

img = cv.imread('rimuru1.jpg', cv.IMREAD_GRAYSCALE) #doc anh va dua ve dang gray 

# Kiểm tra 
if img is None:
    print("Không tìm thấy ảnh! Bạn hãy kiểm tra lại tên file và thư mục nhé.")
else:

    # --- Thuật toán 1: Phân ngưỡng ĐƠN GIẢN (Cố định) vachon moc la 127
    _, th_simple = cv.threshold(img, 127, 255, cv.THRESH_BINARY) #co dau _ la de loai cai anh nguong 127


    # --- Thuật toán 2: Phân ngưỡng THÍCH NGHI (Chống đổ bóng) ---
    # Tự tính ngưỡng cho từng vùng nhỏ kích thước ô vuông là 11x11 pixel
    # Số 2 ở cuối là hằng số trừ bớt đi để ảnh bớt bị lem nhem (nhiễu)
    th_adaptive = cv.adaptiveThreshold(img, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, #lay trung binh cua 121 diem anh sau do tru di hang so c = 2, sau do lay gia tri pixel do so voi cac diem anh trong do. Neu lon hon thi la trang con nho hon thi la den
                                       cv.THRESH_BINARY, 11, 2)


    # --- Thuật toán 3: Phân ngưỡng OTSU (Tự động tìm ngưỡng) --- 
    # Điền đại số 0 vào chỗ cấu hình ngưỡng, OpenCV sẽ hiểu và tự tính toán.
    # Thêm lệnh cộng `+ cv.THRESH_OTSU` để bật tính năng tự động tìm ngưỡng thông minh.
    otsu_threshold, th_otsu = cv.threshold(img, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    #Cho chay nguong tu 0 den 255 sau do se tach ra lam 2 la phe nen (do sang nho hon t) va phe vat the (do sang lon hon t). Sau do ho se tinh ty le phe nen va phe vat the; do sang trung binh cua hai phe roi sau do so sanh khảng cách = tỉ lệ nền x tỷ lệ vật x (trung bình nền - trung bình vật)^2. Cái nào lớn nhất thì sẽ ra kết quả 
    # In ra màn hình xem thuật toán Otsu đã tự chọn con số mấy làm ngưỡng mốc
    print(f"Thuật toán Otsu đã quét toàn bộ ảnh và tự chọn ngưỡng mốc là: {otsu_threshold}")

    # Đặt tên tiêu đề cho 4 ô ảnh
    titles = ['1. Anh Goc', '2. Don Gian (Moc 127)', '3. Thich Nghi (Adaptive)', '4. Tu Dong Otsu']
    images = [img, th_simple, th_adaptive, th_otsu]

    # Vòng lặp vẽ nhanh 4 bức ảnh lên một khung hình (gồm 2 hàng, 2 cột)
    for i in range(4):
        plt.subplot(2, 2, i + 1)      # Chia khung thành lưới 2x2, chọn ô thứ i+1
        plt.imshow(images[i], 'gray') # Vẽ ảnh lên ô dưới dạng ảnh xám (gray)
        plt.title(titles[i])          # Đặt tên tiêu đề cho ô đó
        plt.xticks([]), plt.yticks([]) # Ẩn các vạch thước đo tọa độ x,y cho đỡ rối mắt

    # Hiển thị cửa sổ kết quả lên màn hình máy tính
    plt.show()