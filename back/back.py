import tempfile
from PIL import Image, ImageOps
import streamlit as st
import io

def open_image(uploaded) -> Image.Image:
    """
    Streamlit UploadedFile → PIL.Image(RGB)
    - EXIF 회전 보정 포함.
    - HEIC가 필요하면 pillow-heif 설치 후 주석 해제.
    """
    if uploaded is None:
        raise ValueError("이미지를 업로드해주세요.")
    data = uploaded.getvalue()

    # # HEIC 지원 (pillow-heif 필요)
    # import pillow_heif
    # pillow_heif.register_heif_opener()

    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    return img

import tempfile
up = st.file_uploader("🖼️ 이미지 업로드 (png/jpg/webp 등)", type=["png", "jpg", "jpeg", "webp", "bmp"])
pil_img = open_image(up)
tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".png")


# tmp_file.name 은 로컬 경로 (/tmp/...png 같은 형태)
st.image(pil_img, caption="입력 이미지", use_column_width=True)
st.write("이미지 파일 경로:", tmp_file.name)
import base64
import io

buffer = io.BytesIO()
pil_img.save(buffer, format="PNG")
img_str = base64.b64encode(buffer.getvalue()).decode()
data_url = f"data:image/png;base64,{img_str}"

st.markdown(f'<img src="{data_url}" width="300">', unsafe_allow_html=True)
st.code(data_url[:200] + "...")  # 너무 길어서 앞부분만 출력