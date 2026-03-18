import streamlit as st
import cv2
import numpy as np

st.title("Pocket AOI - Veebiliides")

# Külgriba seaded
st.sidebar.header("Seaded")
threshold = st.sidebar.slider("Tuvastuse täpsus", 0.0, 1.0, 0.7)
box_size = st.sidebar.number_input("Kasti suurus", 50, 400, 200)

# Kaamera pilt (Streamlit kasutab brauseri kaamerat)
img_file_buffer = st.camera_input("Suuna kaamera detailile")

if img_file_buffer is not None:
    # Muudame pildi OpenCV formaati
    bytes_data = img_file_buffer.getvalue()
    cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
    
    # 1. Nupp "ÕPETA" - salvestame näidise sessiooni mällu
    if st.button("SALVESTA NÄIDIS"):
        h, w = cv2_img.shape[:2]
        x1, y1 = w//2 - box_size//2, h//2 - box_size//2
        roi = cv2_img[y1:y1+box_size, x1:x1+box_size]
        st.session_state['template'] = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        st.success("Näidis salvestatud!")

    # 2. Kontrolli detaili
    if 'template' in st.session_state:
        gray_frame = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray_frame, st.session_state['template'], cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        if max_val >= threshold:
            st.metric(label="TULEMUS", value="KORRAS (OK)", delta=f"{int(max_val*100)}% sarnasus")
            st.balloons() # Väike tähistus eduka kontrolli puhul
        else:
            st.error(f"VIGA! Sarnasus ainult {int(max_val*100)}%")