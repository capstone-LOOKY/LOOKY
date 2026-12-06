# YOLO: cx, cy, w, h (전부 0~1 비율)
cx, cy, w, h = 0.621765, 0.362918, 0.520263, 0.681254

# 좌상단/우하단으로 변환 (여전히 0~1 비율)
x0 = cx - w/2
y0 = cy - h/2
x1 = cx + w/2
y1 = cy + h/2

# GeoChat 좌표계(0~100 정수)로 변환
x0_g, y0_g, x1_g, y1_g = round(x0*100), round(y0*100), round(x1*100), round(y1*100)
print(x0_g, y0_g, x1_g, y1_g)