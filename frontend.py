import streamlit as st
import subprocess
import sys

st.set_page_config(page_title="Driver Drowsiness Detection", layout="centered")

st.title("🚗 Real-Time Driver Drowsiness & Distraction Detection")

st.markdown("""
### 📌 Project Description
This system monitors the driver in real time using:
- OpenCV for face detection
- Vision Transformer (ViT)
- Transfer Learning (No training required)

⚠️ Alerts are generated if drowsiness or distraction is detected.
""")

st.markdown("---")

if st.button("▶ Start Driver Monitoring"):
    st.success("Starting camera...")
    subprocess.Popen([sys.executable, "realtime.py"])

st.markdown("---")

st.markdown("""
### 🛠 Technologies Used
- Python
- OpenCV
- Vision Transformer (ViT)
- PyTorch
- Streamlit
""")

st.markdown("👨‍🎓 **Final Year Project – Computer Engineering**")
