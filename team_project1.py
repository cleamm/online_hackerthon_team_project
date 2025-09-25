# app.py
# ============================================================
# "오래된 사진 복원 : AI로 온라인 사진 복원" Hero 섹션 (핑크 배경 제거 / 업로드 UI 제거)
# - 좌측: 타이틀 + 설명문(요구 문구로 교체) + 2개 CTA 버튼(한 벌만, 동일 크기)
# - 우측: Before/After 고정 예시 이미지를 슬라이더로 비교 (오른쪽으로 밀수록 After 더 보임)
# - 외부 의존성: streamlit, pillow(PIL)
# - 이미지 경로: ./assets/before.jpg, ./assets/after.jpg  ← 직접 교체해서 사용
# ============================================================

# 2025/09/22 업데이트
# 1. 카톡 로그인 새 창 실행하지 않고, 같은 세션에서 진행.
# 2. 카톡 로그아웃 1번 내용과 동일.
from DeOldify.deoldify.visualize import get_image_colorizer  # DeOldify 모델
import streamlit.components.v1 as components
import os, hmac, secrets, io, base64, time, PIL, wave
from pathlib import Path
import requests
from transformers import pipeline
import torch
import warnings
import streamlit as st
from typing import Dict, Optional, Tuple
from datetime import datetime
from PIL import Image, ImageOps
import io, hashlib, base64, tempfile, numpy as np
from google import genai                   # SDK 엔트리
from google.genai import types             # 요청/설정 타입들
#from  pyngrok import ngrok

# Streamlit 기본 포트
#PORT = 8501
##ngrok 터널 열기 (http://localhost:8501 → 외부 주소)
#public_url = ngrok.connect(PORT)
#print(f"\n🚀 외부 접속 주소: {public_url}\n")

warnings.filterwarnings("ignore", category=DeprecationWarning)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    TENSOR_DTYPE = torch.bfloat16  # 최신 GPU에서 권장
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    TENSOR_DTYPE = torch.float16  # 맥 MPS는 fp16 권장
else:
    DEVICE = torch.device("cpu")
    TENSOR_DTYPE = torch.float32  # CPU는 fp32 안전

HF_TOKEN = os.getenv("MY_HF_TOKEN", "")
# 1) 가중치 파일 위치/이름(환경변수로도 바꿀 수 있게)
BSRGAN_MODEL_NAME = os.getenv("BSRGAN_MODEL_NAME", "BSRGANx2")           # 예: "BSRGANx2" or "BSRGANx4"
BSRGAN_WEIGHTS_DIR = os.getenv("BSRGAN_WEIGHTS_DIR", "./models")         # 예: ./models
BSRGAN_WEIGHTS_PATH = os.path.join(BSRGAN_WEIGHTS_DIR, BSRGAN_MODEL_NAME + ".pth")
# 혹시 BSRGAN/ 경로로 관리한다면

from models.network_rrdbnet import RRDBNet as bsrnet
_bsr_import_err = "e"

print(f"{bsrnet}")

def _infer_sf(model_name: str) -> int:
    """가중치 파일명에서 scale factor 추론: 'x2' 들어가면 2, 아니면 4로 간주."""
    name = (model_name or "").lower()
    return 2 if "x2" in name else 4

@st.cache_resource(show_spinner=False)
def get_gemini_client():
    """
    Gemini Developer API 클라이언트 생성 (캐시됨)
    - google-genai는 GEMINI_API_KEY 또는 GOOGLE_API_KEY를 자동 인식.
    - 두 변수 모두 있을 땐 GOOGLE_API_KEY가 우선(공식 문서).
    """
    if genai is None:
        raise RuntimeError("google-genai가 설치되어 있지 않습니다. 'pip install google-genai' 후 다시 실행하세요.")
    # 명시적으로 넘기고 싶으면:

    api_key = os.getenv("GEMINI_API_KEY", "AIzaSyBKwSTQGRzcRtii9UO8KN6tLpo2XofKsC8")
    return genai.Client(api_key=api_key)

@st.cache_resource(show_spinner=True)
def load_bsrgan_model(model_name: str = BSRGAN_MODEL_NAME, weights_path: str = BSRGAN_WEIGHTS_PATH):
    """
    BSRGAN 네트워크 + 가중치 1회 로드.
    - fastai/DeOldify와 충돌 피하려고 여기선 torch.float32 고정
    - 반환: (model, sf)
    """
    print(f"{bsrnet}============================>" )
    if bsrnet is None:
        # 네트워크 모듈 임포트 자체가 실패한 상황 -> 개발자가 경로만 수정하면 됨
        raise ImportError(f"BSRGAN 네트워크 임포트 실패. network_bsrgan.py 경로 확인 필요. {_bsr_import_err if '_bsr_import_err' in globals() else ''}")

    sf = _infer_sf(model_name)
    model = bsrnet(in_nc=3, out_nc=3, nf=64, nb=23, gc=32, sf=sf)  # 표준 BSRGAN 구조

    # 가중치 로드(일부 체크포인트는 params_ema 키에 들어있기도 함)
    state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict) and "params_ema" in state:
        state = state["params_ema"]
    model.load_state_dict(state, strict=True)

    # 추론 모드 + 고정
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    # 디바이스/dtype 이동(안전하게 float32)
    model = model.to(device=DEVICE, dtype=torch.float32)

    return model, sf


# --- 텐서 <-> PIL 변환 유틸 (BSRGAN용, 0~1 float32 NCHW) ---
def _pil_to_tensor4(img: Image.Image) -> torch.Tensor:
    """PIL RGB -> FloatTensor [1,3,H,W], 0~1"""
    arr = np.array(img, dtype=np.float32) / 255.0  # [H,W,3], 0~1
    ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()  # [1,3,H,W]
    return ten

def _tensor4_to_pil(t: torch.Tensor) -> Image.Image:
    """FloatTensor [1,3,H,W] -> PIL RGB"""
    t = t.detach().clamp(0, 1).cpu().squeeze(0).permute(1, 2, 0).numpy()  # [H,W,3]
    im = Image.fromarray((t * 255.0 + 0.5).astype("uint8"), mode="RGB")
    return im

def _downscale_if_exceeds(im: Image.Image) -> Image.Image:
    """
    최종 출력이 안전 한계를 넘으면 다운스케일.
    (너가 위에서 정의한 MAX_LONG_SIDE / MAX_PIXELS 사용)
    """
    w, h = im.size
    if max(w, h) <= MAX_LONG_SIDE and (w * h) <= MAX_PIXELS:
        return im
    # 둘 중 더 빡센 비율 적용
    k1 = MAX_LONG_SIDE / max(w, h)
    k2 = (MAX_PIXELS / (w * h)) ** 0.5
    k = min(k1, k2)
    new_w = max(1, int(w * k))
    new_h = max(1, int(h * k))
    return im.resize((new_w, new_h), Image.LANCZOS)

def upscale_with_bsrgan(pil_img: Image.Image) -> Image.Image:
    """
    BSRGAN으로 업스케일 수행.
    - 입력: PIL RGB
    - 출력: PIL RGB (필요시 안전 한계 내로 다운스케일)
    """

    model, sf = load_bsrgan_model()  # 1회 캐시
    inp = _pil_to_tensor4(pil_img).to(device=DEVICE, dtype=torch.float32)

    with torch.no_grad():
        # CUDA면 autocast 써도 되지만 호환성 위해 일단 정직하게 float32
        out = model(inp)

    out_img = _tensor4_to_pil(out)

    # 혹시 출력이 너무 크면 안전 한계로 다운스케일
    out_img = _downscale_if_exceeds(out_img)
    return out_img

@st.cache_resource(show_spinner=True)
def load_colorizer(render_factor: int = 35):
    """DeOldify colorizer를 1회만 로드해서 재사용"""
    try:
        # 네 코드 시그니처 호환 (render_factor 인자를 받는 버전)
        return get_image_colorizer(render_factor=render_factor)
    except TypeError:
        # 표준 DeOldify 시그니처(artistic/stable 플래그) 대응
        return get_image_colorizer(artistic=True)

def _save_uploaded_to_temp(uploaded) -> Path:
    """Streamlit UploadedFile → RGB JPEG 임시 파일 저장 후 경로 반환"""
    if hasattr(uploaded, "read"):
        img = Image.open(uploaded)
    elif isinstance(uploaded, (bytes, bytearray, io.BytesIO)):
        img = Image.open(io.BytesIO(uploaded))
    else:
        raise ValueError("업로드 형식을 인식할 수 없습니다.")
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")
    tmp_dir = Path(tempfile.mkdtemp(prefix="deoldify_"))
    in_path = tmp_dir / "input.jpg"
    img.save(in_path, format="JPEG")
    return in_path

def _run_colorization(vis, src_path: Path, render_factor: int, results_dir: Path) -> Image.Image:
    """실제 채색 실행: get_transformed_image 우선, 없으면 plot_transformed_image로 파일 생성 후 로드"""
    results_dir.mkdir(parents=True, exist_ok=True)
    get_img = getattr(vis, "get_transformed_image", None)
    if callable(get_img):
        out = get_img(src_path, render_factor=render_factor)
        return out.convert("RGB") if out.mode != "RGB" else out

    vis.plot_transformed_image(
        src_path,
        render_factor=render_factor,
        results_dir=results_dir,
        post_process=True,
        figsize=(12, 12),
        compare=False
    )
    candidates = sorted(
        [p for p in results_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")],
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )
    if not candidates:
        raise RuntimeError("채색 결과 파일을 찾지 못했습니다.")
    return Image.open(candidates[0]).convert("RGB")
# <<< PATCH B
@st.cache_resource
def load_model():
    return pipeline(
        "image-text-to-text",
        model="google/gemma-3n-e2b-it",
        device=DEVICE,
        torch_dtype=torch.bfloat16,
        token=HF_TOKEN
    )
def reset_images_and_story():
    """
    업로드/후처리로 생긴 모든 UI 상태를 초기화.
    - file_uploader는 key를 변경해야 리셋됨 → uploader_key += 1
    - 세션에 올려둔 이미지/스토리/오디오 바이트 등은 pop()으로 제거
    - 임시 파일을 따로 저장해놨다면 안전하게 삭제
    - 마지막에 st.rerun()으로 화면을 깔끔하게 재그리기
    """
    ss = st.session_state

    # 1) 우리가 사용하는 상태 키 전부 삭제
    for k in IMAGE_STATE_KEYS:
        if k in ss:
            # tmp_paths는 파일 경로 리스트일 수 있음 → 실제 파일 삭제 시도
            if k == "tmp_paths" and isinstance(ss[k], (list, tuple)):
                for p in ss[k]:
                    try:
                        Path(p).unlink(missing_ok=True)  # 없으면 그냥 통과
                    except Exception:
                        pass
            ss.pop(k, None)

    # 2) 업로더 위젯 새로고침(키 변경)
    ss["uploader_key"] += 1

    # 3) 깔끔하게 다시 그리기 (남아있는 st.image/st.markdown 출력도 리셋)
    st.rerun()
def tts_synthesize_to_wav(
    text: str,
    voice_name: str = "Kore",   # 사전 빌드 음성 이름 (공식 문서 예시)
    rate: int = 24000,          # 샘플레이트 (문서 예시와 동일)
    channels: int = 1,          # 모노
    sample_width: int = 2       # 16-bit PCM
) -> bytes:
    """
    입력 텍스트를 Gemini TTS로 합성하고, 브라우저 재생 가능한 WAV 바이트로 반환.
    - 모델: gemini-2.5-flash-preview-tts
    - 응답 모달리티: AUDIO (PCM)
    - PCM을 wave 모듈로 WAV 컨테이너에 포장해서 반환.
    """
    if not text or not text.strip():
        raise ValueError("합성할 텍스트가 비어 있습니다.")

    client = get_gemini_client()

    # Gemini API 호출: 오디오(PCM) 생성
    resp = client.models.generate_content(
        model="gemini-2.5-flash-preview-tts",
        contents=text,  # 한국어 텍스트면 자동으로 ko-KR 처리됨(자동 감지)
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],     # 오디오 응답
            speech_config=types.SpeechConfig(  # 음성 설정
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=voice_name  # 'Kore', 'Puck', 등
                    )
                )
            ),
        ),
    )

    # SDK(Python) 응답은 PCM 바이트를 바로 줌 (REST는 base64이지만 SDK는 디코딩 완료 상태)
    pcm = resp.candidates[0].content.parts[0].inline_data.data

    # PCM → WAV 래핑 (브라우저/st.audio 재생 위해)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return buf.getvalue()

# ------------------------------
# [설정] 페이지 레이아웃
#  - layout="wide": 가로 폭 넓게
#  - 사이드바는 기본 접힘 상태
# ------------------------------
st.set_page_config(layout="wide", initial_sidebar_state="collapsed")
# ================================
# Kakao OAuth 설정
# ================================
REST_API_KEY = os.getenv("KAKAO_REST_API_KEY", "")
REDIRECT_URI = os.getenv("KAKAO_REDIRECT_URI", "")
STATE_SECRET = os.getenv("KAKAO_STATE_SECRET", "")

KAKAO_AUTH_URL = "https://kauth.kakao.com/oauth/authorize"
KAKAO_TOKEN_URL = "https://kauth.kakao.com/oauth/token"
KAKAO_USER_URL = "https://kapi.kakao.com/v2/user/me"


AUTHORIZE_URL = "https://kauth.kakao.com/oauth/authorize"
TOKEN_URL = "https://kauth.kakao.com/oauth/token"
USERME_URL = "https://kapi.kakao.com/v2/user/me"
STATE_TTL_SEC = 5 * 60

# 🔑 file_uploader를 비우려면 'key'를 바꿔 다시 렌더링해야 함
#    - 버튼을 눌러 이 값을 증가시키면 업로더가 새로 그려지며 선택 파일이 사라짐
if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0

# (선택) 우리가 지울 후보 키 목록 (프로젝트에 맞춰 추가/수정)
# - 원본/복원/채색/업스케일 결과, 비교쌍, 스토리/오디오 등
IMAGE_STATE_KEYS = [
    "uploaded_file",            # 업로더에서 받는 원본 파일(PIL or UploadedFile 등)
    "uploaded_files",           # 다중 업로드 사용 시 리스트
    "raw_image", "input_image", # 네가 쓰는 실제 키로 바꾸면 됨
    "before_pil", "after_pil",
    "colorized_pil", "denoised_pil", "upscaled_pil",
    "compare_pair",
    # 스토리/오디오 관련
    "story",                    # {"text": ..., "tts_wav": ...} 식으로 쓰고 있다면 이것만 지워도 됨
    "tts_wav",                  # 개별 키로 쓰는 경우 대비
    # 임시 파일 경로 모음(있다면)
    "tmp_paths",
]

def _hmac_sha256(key: str, msg: str) -> str:
    return hmac.new(key.encode(), msg.encode(), hashlib.sha256).hexdigest()


def make_state() -> str:
    ts = str(int(time.time()))
    nonce = secrets.token_urlsafe(8)
    raw = f"{ts}.{nonce}"
    sig = _hmac_sha256(STATE_SECRET, raw)
    return f"{raw}.{sig}"


def verify_state(state: str) -> bool:
    if not state or state.count(".") != 2:
        return False
    ts, nonce, sig = state.split(".")
    expected = _hmac_sha256(STATE_SECRET, f"{ts}.{nonce}")
    if not hmac.compare_digest(sig, expected):
        return False
    try:
        ts_i = int(ts)
    except ValueError:
        return False
    if time.time() - ts_i > STATE_TTL_SEC:
        return False
    return True


def build_auth_url() -> str:
    state = make_state()
    return (
        f"{AUTHORIZE_URL}"
        f"?client_id={REST_API_KEY}"
        f"&redirect_uri={REDIRECT_URI}"
        f"&response_type=code"
        f"&state={state}"
    )


def exchange_code_for_token(code: str) -> dict:
    data = {
        "grant_type": "authorization_code",
        "client_id": REST_API_KEY,
        "redirect_uri": REDIRECT_URI,
        "code": code,
        "client_secret": STATE_SECRET
    }
    response = requests.post(TOKEN_URL, data=data, timeout=10)
    response.raise_for_status()
    return response.json()


def get_user_profile(access_token: str) -> dict:
    response = requests.get(
        USERME_URL,
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def extract_profile(user_me: dict):
    account = (user_me or {}).get("kakao_account", {}) or {}
    profile = account.get("profile", {}) or {}
    nickname = profile.get("nickname") or None
    img = profile.get("profile_image_url") or profile.get("thumbnail_image_url") or None
    if not nickname or not img:
        props = (user_me or {}).get("properties", {}) or {}
        nickname = nickname or props.get("nickname")
        img = img or props.get("profile_image") or props.get("thumbnail_image")
    return nickname, img


# ------------------------------[ 2) 콜백/로그아웃 처리 ]------------------------
_query_params = (
    st.query_params if hasattr(st, "query_params") else st.experimental_get_query_params()
)


def _first_param(name: str):
    value = _query_params.get(name)
    return value[0] if isinstance(value, list) and value else value


if _first_param("logout") == "1":
    st.session_state.pop("kakao_token", None)
    st.session_state.pop("kakao_profile", None)
    if hasattr(st, "query_params"):
        st.query_params.clear()
    else:
        st.experimental_set_query_params()
    st.rerun()
error = _first_param("error")
error_description = _first_param("error_description")
code = _first_param("code")
state = _first_param("state")
if error:
    st.error(f"카카오 인증 에러: {error}\n{error_description or ''}")
elif code:
    if not verify_state(state):
        st.error("state 검증 실패(CSRF/만료). 다시 시도해주세요.")
    else:
        try:
            token_json = exchange_code_for_token(code)
            st.session_state.kakao_token = token_json
            st.session_state.kakao_profile = get_user_profile(token_json["access_token"])

            # === 팝업 창이면 토큰을 부모창으로 전달 ===
            if hasattr(st, "query_params"):
                st.query_params.clear()
            else:
                st.experimental_set_query_params()
            st.rerun()
        except requests.HTTPError as exc:
            st.exception(exc)

# ------------------------------
# [경로] 예시 이미지 파일 경로 (수정 지점)
#  - 너가 가진 Before/After 샘플로 교체해서 쓰면 됨
# ------------------------------
BEFORE_PATH = Path("before.png")  # 복원 전(흑백) 예시
AFTER_PATH = Path("after.png")  # 복원 후(컬러) 예시


# ------------------------------
# [유틸] PIL 이미지 → data URI(base64)
#  - HTML <img src="data:..."> 로 바로 박아 넣기 위해 사용
# ------------------------------
def pil_to_data_uri(img: Image.Image, fmt: str = "JPEG", quality: int = 90) -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


# ------------------------------
# [유틸] 예시 이미지 로드 + 가벼운 리사이즈
#  - 너무 큰 이미지는 성능/메모리 고려해서 폭을 제한
#  - 반환: (before_img, after_img, 추천_높이_px)
# ------------------------------
def load_examples(max_width: int = 300):
    if not BEFORE_PATH.exists() or not AFTER_PATH.exists():
        st.error("예시 이미지가 없습니다. before.jpg, after.jpg 를 넣어주세요.")
        st.stop()

    before = Image.open(BEFORE_PATH).convert("RGB")
    after = Image.open(AFTER_PATH).convert("RGB")

    # 폭 제한 - 비율 유지
    def shrink(im: Image.Image) -> Image.Image:
        if im.width > max_width:
            h = int(im.height * (max_width / im.width))
            return im.resize((max_width, h))
        return im

    before = shrink(before)
    after = shrink(after)

    # 미리보기 높이 추정: 가로형 기준으로 300~520 사이에서 적당히 잡음
    est_h = int(after.height * min(1.0, 800 / max(after.width, 1)))  # 폭 900 기준 비율
    est_h = max(300, min(est_h, 520))
    return before, after, est_h


# ------------------------------
# [UI/CSS] 스타일 정의
#  - 핑크 배경 제거(흰 배경 카드)
#  - 왼쪽 영역 '세로 가운데 정렬' (justify-content:center)
#  - 텍스트는 좌측 정렬 유지
#  - 버튼은 '한 벌만' 남기고 동일 크기 보장(고정 높이/최소 폭)
# ------------------------------
st.markdown("""
<style>

/* Streamlit 기본 상단 패딩 제거 */
.block-container {
  padding-top: 0rem !important;
  padding-bottom: 0rem !important;
}


/* 전체 폰트 */
html, body, [class*="css"]{
  font-family: ui-sans-serif, -apple-system, system-ui, "Apple SD Gothic Neo", "Noto Sans KR", "Segoe UI", Roboto, "Helvetica Neue", Arial;
}

.hero-wrap {
  margin-top: 130px;       /* 원하는 상단 여백 */
  padding: 24px 28px;
  background: #ffffff;
  border: 1px solid rgba(15,23,42,0.06);
  border-radius: 24px;
  box-shadow: 0 18px 50px -26px rgba(15,23,42,0.25);
}


/* 2열 그리드 */
.hero-grid{
  display: grid;
  grid-template-columns: minmax(0,1.1fr) minmax(0,0.9fr);
  gap: 42px;
  align-items: stretch;                 /* 양쪽 동일 높이로 늘림 */
}

/* 왼쪽 스택: 세로 가운데 정렬, 좌측 정렬 유지 */
.left-stack{
  display: flex; flex-direction: column;
  justify-content: center;              /* ← 가운데 위치(세로) */
  text-align: left;                     /* ← 텍스트는 좌측 정렬 */
  height: var(--hero-h, 360px);         /* 파이썬에서 동적으로 주입 */
}

/* 타이틀 */
.hero-title{ font-size: 4.5rem; line-height: 1.15; font-weight: 800; letter-spacing: -0.02em; text-align: center;   /* 가운데 정렬 */}
.hero-title .em{ color:#ec4899; }

/* 설명문(요구 문구로 교체) */
.hero-sub{font-family: 'Pretendard', 'Noto Sans KR', sans-serif;
  font-size: 1.2rem;
  color: #444;
  line-height: 3.7;text-align: center;}

/* 버튼 한 벌(동일 크기 보장) */
.btn-wrap {
  display: flex;               /* 버튼을 가로로 나란히 */
  justify-content: center;     /* 가로 가운데 정렬 */
  gap: 16px;                   /* 버튼 사이 여백 */
  margin-top: 24px;            /* 위쪽 공간 */
}

.cta-btn{
  display:inline-flex; align-items:center; justify-content:center;
  height: 48px;                         /* ← 동일 높이 */
  min-width: 240px;                     /* ← 최소 폭統一 */
  padding: 0 18px; border-radius: 12px; font-weight: 800;
  text-decoration:none !important; cursor:pointer;
  border: 2px solid transparent;
  box-shadow: 0 1px 2px rgba(0,0,0,.06);
}

.kakao-btn, .guest-btn {
  background:#fff;
  color:#ec4899 !important;
  border:2px solid #f9a8d4;
  padding:12px 20px;
  border-radius: 8px;
  font-weight: 600;
  cursor: pointer;

  /* ⬇️ 언더라인 제거 + 버튼처럼 중앙 정렬 */
  text-decoration: none !important;
  display: inline-flex; align-items:center; justify-content:center;
}

/* 앵커 상태 전부 무조건 언더라인 제거 */
a.guest-btn:link,
a.guest-btn:visited,
a.guest-btn:hover,
a.guest-btn:active { text-decoration: none !important; }
/* 우측 비교 위젯 컨테이너 */
.compare-wrap{
  position: relative; width:100%;
  border-radius: 18px; overflow: hidden;
  border:1px solid rgba(15,23,42,0.08);
}
.compare-wrap img{
  position:absolute; inset:0; width:100%; height:100%; object-fit:cover;
  user-select:none; -webkit-user-drag:none;
}
.compare-slider{
  -webkit-appearance:none; appearance:none;
  position:absolute; left:5%; right:5%; bottom:12px; height:22px; z-index:30; background:transparent;
}
.compare-slider::-webkit-slider-thumb{
  -webkit-appearance:none; appearance:none; width:22px; height:22px; border-radius:999px;
  background:#111; border:2px solid #fff; box-shadow:0 2px 5px rgba(0,0,0,.25);
}
.compare-slider::-webkit-slider-runnable-track{ height:3px; background:rgba(15,23,42,0.15); border-radius:999px; }
.hero-divider{ position:absolute; top:0; bottom:0; width:2px; background:#fff; mix-blend-mode:difference; z-index:20; }
.badge{ position:absolute; top:12px; padding:6px 10px; border-radius:999px; font-weight:700; font-size:12px; color:#111;
        background:rgba(255,255,255,0.9); border:1px solid rgba(0,0,0,.06); z-index:25; }
.badge.before{ left:12px; } .badge.after{ right:12px; }

@media (max-width: 900px){
  .hero-grid{ grid-template-columns: 1fr; gap:22px; }
  .cta-btn{ min-width: unset; width: 100%; }   /* 모바일에선 버튼이 폭 100%로 */
}
.compare-wrap {
  position: relative;
  width: 100%;
  overflow: hidden;
}
.compare-wrap img {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
}
</style>
""", unsafe_allow_html=True)

# --- Smooth scroll (global) ---
st.markdown("""
<style>
/* Global smooth scrolling for anchor jumps */
html, body, [data-testid="stAppViewContainer"], .main, .block-container { 
  scroll-behavior: smooth !important; 
}
#page-bottom { scroll-margin-top: 0; }
#restore-app { scroll-margin-top: 24px; }  /* If you ever scroll to restore section */
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
/* 1) Streamlit 슬라이더/범용 range 입력, 전역에서 감추기 */
[data-testid="stSlider"],
input[type="range"]{
  display: none !important;
  height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  border: 0 !important;
}

/* 2) 혹시 슬라이더를 감싸는 빈 컨테이너가 남아있으면 공간도 제거 */
.block-container > div:has([data-testid="stSlider"]) {
  display: none !important;
  height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
}

/* 3) 타이틀과 히어로 사이 불필요한 빈 블록 제거(안전장치) */
.block-container > div:empty {
  display: none !important;
}

/* 4) 상단/중앙 여백 최소화(이미 넣어놨더라도 한번 더 확실히) */
.block-container{
  padding-top: 0 !important;
  padding-bottom: 0 !important;
  margin-top: 0 !important;
  margin-bottom: 0 !important;
}
.main-title{ margin: 8px 0 12px 0 !important; }
</style>
""", unsafe_allow_html=True)

# ------------------------------
# [데이터] 예시 이미지 로드
# ------------------------------
before_img, after_img, hero_h = load_examples(max_width=750)
st.markdown("""
<style>

/* ✅ Streamlit 기본 패딩 제거 */
.block-container {
  padding-top: 0rem !important;
  padding-bottom: 0rem !important;
  margin-top: 0rem !important;
  margin-bottom: 0rem !important;
}

/* 전체 폰트 */
html, body, [class*="css"] {
  font-family: ui-sans-serif, -apple-system, system-ui, "Apple SD Gothic Neo", "Noto Sans KR", "Segoe UI", Roboto, "Helvetica Neue", Arial;
}

/* ✅ 메인 타이틀 (애니메이션) */
.main-title {
  font-size: 6rem;
  font-weight: 800;
  text-align: center;
  margin: 10px 0 20px 0;   /* 👈 상단/하단 여백 최소화 */
  line-height: 1.1;
}

.main-title span {
  display: inline-block;
  opacity: 0;
  animation: drop 0.8s ease forwards;
  animation-fill-mode: forwards;
}

/* 애니메이션 효과 */
@keyframes drop {
  0% { transform: translateY(-150px); opacity: 0; }
  60% { transform: translateY(20px); opacity: 1; }
  80% { transform: translateY(-10px); }
  100% { transform: translateY(0); opacity: 1; }
}

/* 각 글자 딜레이 */
.main-title span:nth-child(1){ animation-delay: 0.3s; }
.main-title span:nth-child(2){ animation-delay: 0.5s; }
.main-title span:nth-child(3){ animation-delay: 0.7s; }
.main-title span:nth-child(4){ animation-delay: 0.9s; }
.main-title span:nth-child(5){ animation-delay: 1.1s; }
.main-title span:nth-child(6){ animation-delay: 1.3s; }
.main-title span:nth-child(7){ animation-delay: 1.5s; }
.main-title span:nth-child(8){ animation-delay: 0.3s; }

/* ✅ Hero 섹션 */
.hero-wrap {
  margin-top: 0px;    /* 👈 위쪽 여백 없앰 */
  padding: 24px 28px;
  background: #ffffff;
  border: 1px solid rgba(15,23,42,0.06);
  border-radius: 24px;
  box-shadow: 0 18px 50px -26px rgba(15,23,42,0.25);
}

</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="main-title">
  <span>"</span>
  <span>복</span>
  <span>원</span>
  <span>이</span>
  <span> </span>
  <span>되</span>
  <span>.</span>
  <span>"</span>
</div>
""", unsafe_allow_html=True)
# 👇 team_project1.py 안에서 아래 CSS 블록 찾아서 주석 처리
# st.markdown("""
# <style>
# [data-baseweb="input"],
# [data-testid="stTextInput"] {
#   display: none !important;
#   visibility: hidden !important;
#   height: 0 !important;
#   margin: 0 !important;
#   padding: 0 !important;
#   border: 0 !important;
# }
# </style>
# """, unsafe_allow_html=True)

# st.markdown("""
# <style>
# /* ✅ Streamlit 내부 검색/입력 박스 wrapper까지 싹 없애기 */
# [data-testid="stTextInput"] {
#  display: none !important;
#  visibility: hidden !important;
#  height: 0 !important;
#  margin: 0 !important;
#  padding: 0 !important;
#  border: 0 !important;
# }
# </style>
# """, unsafe_allow_html=True)

st.markdown("""
<style>
/* ✅ Streamlit 기본 상단/하단 여백 제거 */
.block-container {
  padding-top: 0rem !important;
  padding-bottom: 0rem !important;
  margin-top: 0rem !important;
  margin-bottom: 0rem !important;
}


/* ✅ 불필요한 빈 div 제거 (타이틀과 본문 사이 길다란 박스 방지) */
.block-container > div:empty,
.block-container > div:has([data-testid="stVerticalBlock"]):empty {
  display: none !important;
  height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  border: 0 !important;
}

/* ✅ 메인 타이틀 바로 밑에 자동 생성되는 div 강제 제거 */
.main-title + div {
  display: none !important;
  margin: 0 !important;
  padding: 0 !important;
  height: 0 !important;
}

/* ✅ 본문 영역도 최소 여백만 남기기 */
.hero-wrap {
  margin-top: 0px !important;   /* 👈 위쪽 빈칸 제거 */
  padding-top: 24px;
  padding-bottom: 24px;
}
</style>
""", unsafe_allow_html=True)

# 왼쪽 스택의 높이를 파이썬에서 CSS 변수로 주입 → 세로 가운데 정렬 기준이 됨
st.markdown(f"""
<style>
  .left-stack{{ height:{hero_h}px; }}
</style>
""", unsafe_allow_html=True)


# HTML로 비교 위젯 렌더링 (오른쪽으로 밀면 After↑)
# ------------------------------
# [우측 비교 위젯] Before/After 슬라이더
# ------------------------------

def render_compare(before_b64: str, after_b64: str, start: int = 50, height_px: int = 400):
    html = f"""
<style>

.block-container {{
  padding-top: 0rem !important;
  padding-bottom: 0rem !important;
  margin-top: 0rem !important;
  margin-bottom: 0rem !important;
}}
.compare-wrap {{
  position: relative;
  width: 100%;
  height: {height_px}px;
  overflow: hidden;
  user-select: none;
}}
.compare-wrap img {{
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;

  /* 🛠 드래그/선택 방지 */
  user-select: none;       /* 텍스트/이미지 선택 안되게 */
  -webkit-user-drag: none; /* Safari/Chrome에서 이미지 드래그 방지 */
  pointer-events: none;    /* 마우스 이벤트 막음 (divider만 잡힘) */
}}
.hero-divider {{
  position: absolute;
  top: 0; bottom: 0;
  width: 3px;
  background: #fff;
  mix-blend-mode: difference;
  cursor: ew-resize;
  z-index: 20;
  transition: left 0.12s ease-out;       /* ← 이동 부드럽게 */
}}
.badge {{
  position: absolute;
  top: 12px;
  padding: 4px 8px;
  background: rgba(255,255,255,0.9);
  border-radius: 6px;
  font-weight: 700;
  font-size: 12px;
  z-index: 30;
}}
.badge.before {{ left: 12px; }}
.badge.after  {{ right: 12px; }}
</style>

<div class="compare-wrap" id="compare-box">
  <span class="badge after">Before</span>
  <span class="badge before">After</span>
  <img class="hero-img before" src="{before_b64}" />
  <img class="hero-img after"  src="{after_b64}" style="clip-path: inset(0 {100 - start}% 0 0);" />
  <div class="hero-divider" id="divider" style="left:{start}%"></div>
</div>

<script>
(function(){{
  var wrap = document.getElementById("compare-box");
  var afterImg = wrap.querySelector(".hero-img.after");
  var divider  = document.getElementById("divider");
  var dragging = false;
  var lastX = null;

  function updatePos(x) {{
    var rect = wrap.getBoundingClientRect();
    var offsetX = x - rect.left;
    var percent = Math.max(0, Math.min(100, (offsetX / rect.width) * 100));
    afterImg.style.clipPath = "inset(0 " + (100 - percent) + "% 0 0)";
    divider.style.left = percent + "%";
  }}

  function smoothUpdate(x) {{
    lastX = x;
    requestAnimationFrame(function(){{
      if (lastX !== null) {{
        updatePos(lastX);
        lastX = null;
      }}
    }});
  }}

  // 마우스
  wrap.addEventListener("mousedown", function(e) {{
    dragging = true;
    smoothUpdate(e.clientX);
  }});
  document.addEventListener("mouseup", function() {{ dragging = false; }});
  document.addEventListener("mousemove", function(e) {{
    if (!dragging) return;
    smoothUpdate(e.clientX);
  }});

  // 터치
  wrap.addEventListener("touchstart", function(e) {{
    dragging = true;
    smoothUpdate(e.touches[0].clientX);
  }});
  document.addEventListener("touchend", function() {{ dragging = false; }});
  document.addEventListener("touchmove", function(e) {{
    if (!dragging) return;
    smoothUpdate(e.touches[0].clientX);
  }});
}})();
</script>
"""
    components.html(html, height=height_px + 40)


st.markdown("""
<style>
/* 1) Streamlit 슬라이더/범용 range 입력, 전역에서 감추기 */
[data-testid="stSlider"],
input[type="range"]{
  display: none !important;
  height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  border: 0 !important;
}

/* 2) 혹시 슬라이더를 감싸는 빈 컨테이너가 남아있으면 공간도 제거 */
.block-container > div:has([data-testid="stSlider"]) {
  display: none !important;
  height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
}

/* 3) 타이틀과 히어로 사이 불필요한 빈 블록 제거(안전장치) */
.block-container > div:empty {
  display: none !important;
}

/* 4) 상단/중앙 여백 최소화(이미 넣어놨더라도 한번 더 확실히) */
.block-container{
  padding-top: 0 !important;
  padding-bottom: 0 !important;
  margin-top: 0 !important;
  margin-bottom: 0 !important;
}
.main-title{ margin: 8px 0 12px 0 !important; }
</style>
""", unsafe_allow_html=True)

# 데이터 URI 변환
before_b64 = pil_to_data_uri(before_img, fmt="JPEG", quality=90)
after_b64 = pil_to_data_uri(after_img, fmt="JPEG", quality=90)

# ------------------------------
# [레이아웃] 좌(텍스트) / 우(미리보기)
# ------------------------------
with st.container():
    left_col, right_col = st.columns([0.9, 0.8])

    with left_col:
        # 로그인 성공 여부 확인
        if "kakao_profile" in st.session_state:
            # ===== 로그인됨: CTA 한 개(이미지 복원하러 가기!) =====
            st.markdown(
                '''
                <div class="left-stack">
                    <div class="hero-title">오래된 사진 복원 :<br> <span class="em">AI로 온라인 사진 복원</span></div>
                    <div class="hero-sub">바랜 사진 속 미소가 다시 빛나고, 잊힌 장면들이 생생하게 살아납니다.</div>
                    <div class="btn-wrap">
                        <a href="#c33b860f" class="guest-btn cta-btn" role="button" target="_self">이미지 복원하러 가기!</a>
                    </div>
                </div>
                ''',
                unsafe_allow_html=True
            )

            # (사이드바 프로필 영역은 기존 그대로 유지)
            with st.sidebar:
                profile = st.session_state["kakao_profile"]
                nickname, img = extract_profile(profile)

                # 사이드바 헤더 숨김(필요 시)
                st.markdown("""
                <style>
                  /* 기본 사이드바 헤더 영역 제거 */

                  section[data-testid="stSidebar"][aria-expanded="true"]{
                    width: 320px !important;
                    background-color: #f9f9f9;
                    padding: 16px 14px 24px 14px;
                    border-right: 1px solid rgba(0,0,0,0.06);
                  }
                  .sb-card{
                    background:#fff; border:1px solid #e5e7eb; border-radius:16px;
                    padding:16px; box-shadow:0 6px 18px -12px rgba(16,24,40,.2);
                    text-align:center;
                  }
                  .sb-avatar{
                    width:96px; height:96px; border-radius:999px; object-fit:cover;
                    border:3px solid #ffe4ef; display:block; margin:0 auto 10px auto;
                  }
                  .sb-name{ font-weight:800; font-size:1.05rem; margin:6px 0 2px; }
                  .sb-id{ color:#6b7280; font-size:.85rem; }
                  .sb-row{ display:flex; gap:8px; margin-top:14px; }
                  .sb-btn{
                    flex:1 1 0; padding:10px 12px; border-radius:10px; font-weight:700;
                    border:1.5px solid #f9a8d4; background:#fff; color:#ec4899; text-decoration:none !important;
                    display:inline-flex; align-items:center; justify-content:center; cursor:pointer;
                  }
                  .sb-btn:hover{ background:#fff5fa; }
                </style>
                """, unsafe_allow_html=True)

                # 안전한 기본값(닉네임/이미지 없을 때 대비)
                display_name = nickname or "카카오 사용자"
                avatar_url = img or "https://raw.githubusercontent.com/encharm/Font-Awesome-SVG-PNG/master/black/png/64/user.png"

                # 프로필 카드
                st.markdown(
                    f"""
                    <div class="sb-card">
                      <img class="sb-avatar" src="{avatar_url}" alt="profile"/>
                      <div class="sb-name">{display_name}</div>
                      <div class="sb-id">카카오 연동 완료</div>
                      <div class="sb-row">
                        <a class="sb-btn" href="?logout=1" target="_self">로그아웃</a>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        else:
            # ===== 로그인 전: 카카오 + 게스트 두 버튼 =====
            login_url = build_auth_url()
            st.markdown(
                f'''
                <div class="left-stack">
                    <div class="hero-title">오래된 사진 복원 :<br> <span class="em">AI로 온라인 사진 복원</span></div>
                    <div class="hero-sub">바랜 사진 속 미소가 다시 빛나고, 잊힌 장면들이 생생하게 살아납니다.</div>
                    <div class="btn-wrap">
                        <a href="{login_url}" class="kakao-btn cta-btn" role="button" target="_self">카카오 계정으로 계속</a>
                        <a href="#5cddbc06" class="guest-btn cta-btn" role="button" target="_self">게스트 모드로 먼저 체험하기</a>
                    </div>
                </div>
                ''',
                unsafe_allow_html=True
            )

            # 로그인 전엔 사이드바 숨김 (기존 유지)
            st.markdown("""
            <style>
            [data-testid="stSidebar"]{ display:none !important; }
            [data-testid="collapsedControl"]{ display:none !important; }
            </style>
            """, unsafe_allow_html=True)

    with right_col:
        render_compare(before_b64, after_b64, start=50, height_px=hero_h)
# --- 게스트 모드 버튼 클릭 시 복원 섹션으로 스무스 스크롤 ---
st.markdown("""
 <style>
    @media (max-width: 768px) {
      [data-testid="column"]:first-child { flex: 1 1 100% !important; }
      [data-testid="column"]:last-child { flex: 1 1 100% !important; }
    }
    </style>
<script>
(function () {
  function scrollToRestore() {
    var t = document.getElementById('restore-app')
         || document.getElementById('restore-title');
    if (!t) { window.location.hash = '#restore-app'; return; }
    try { t.scrollIntoView({ behavior: 'smooth', block: 'start' }); }
    catch (e) { window.location.hash = '#restore-app'; }
  }

  function bindGuestBtn() {
    var btns = document.querySelectorAll('button.guest-btn');
    btns.forEach(function (b) {
      if (b.dataset.bound === '1') return;
      b.dataset.bound = '1';
      b.addEventListener('click', function (e) {
        e.preventDefault();
        scrollToRestore();
      });
    });
  }

  // 초기 + 재렌더 대비
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bindGuestBtn);
  } else {
    bindGuestBtn();
  }
  new MutationObserver(bindGuestBtn).observe(document.body, { childList: true, subtree: true });
})();
</script>
""", unsafe_allow_html=True)

# =====================[ 사진 복원 기능 + 워크플로우 (추가 블록) ]=====================
# ⚠️ 기존 team_project1.py 내용은 절대 수정하지 않고, 이 블록만 파일 맨 하단에 추가하세요.


# =====================[ 사진 복원 기능 + 워크플로우 (정돈본) ]====================
# ✅ 노이즈 제거(denoise) 전부 제거
# ✅ 사용자가 '흑백/컬러' 선택 → 업로드 직후 자동 컬러화(흑백 선택 시)
# ✅ 수동 '컬러화' 버튼 제거 (요청 반영)
# ✅ 업스케일 시 해상도 폭주 방지: MAX_LONG_SIDE / MAX_PIXELS 한계 적용 + 버튼 자동 비활성
# ---------- 한계값(성능 안전장치) ----------
MAX_LONG_SIDE = 3000  # 긴 변 최대 3000px
MAX_PIXELS = 8_000_000  # 총 픽셀 800만(약 8MP) 이상 금지


# ---------- 세션 상태 ----------
def ensure_restoration_state() -> Dict:
    if "restoration" not in st.session_state:
        st.session_state.restoration = {
            "upload_digest": None,
            "original_bytes": None,
            "description": "",
            "current_bytes": None,
            "counts": {"color": 0, "upscale": 0, "story": 0},
            "history": [],
            "story": None,
            "file_name": None,
        }
    return st.session_state.restoration


# ---------- 바이트 ↔ PIL ----------
def image_from_bytes(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def image_to_bytes(image: Image.Image, fmt: str = "JPEG", quality: int = 90) -> bytes:
    buf = io.BytesIO()
    params = {}
    if fmt.upper() == "JPEG":
        params = {"quality": quality, "optimize": True}
    image.save(buf, format=fmt, **params)
    return buf.getvalue()


def _bounded_next_size(w: int, h: int, scale: float = 2.0) -> Tuple[int, int]:
    """요청 스케일을 적용하되, MAX_LONG_SIDE / MAX_PIXELS를 넘지 않도록 보정한 다음 크기."""
    tw, th = int(w * scale), int(h * scale)

    # 1) 긴 변 제한
    long_side = max(tw, th)
    if long_side > MAX_LONG_SIDE:
        k = MAX_LONG_SIDE / long_side
        tw = max(1, int(tw * k))
        th = max(1, int(th * k))

    # 2) 총 픽셀 제한
    if tw * th > MAX_PIXELS:
        k = (MAX_PIXELS / (tw * th)) ** 0.5
        tw = max(1, int(tw * k))
        th = max(1, int(th * k))

    return tw, th


def can_upscale_more_image(img: Image.Image) -> bool:
    w, h = img.size
    tw, th = _bounded_next_size(w, h, 2.0)
    return (tw > w) and (th > h)


def upscale_image(image: Image.Image) -> Image.Image:
    w, h = image.size
    tw, th = _bounded_next_size(w, h, 2.0)
    if tw <= w or th <= h:
        # 더 키울 수 없으면 원본 반환
        return image.copy()
    return image.resize((tw, th), Image.LANCZOS)


# ---------- 상태/히스토리 ----------
def format_status(c: Dict[str, int]) -> str:
    colored = "✔" if c.get("color", 0) > 0 else "✖"
    return f"[컬러화 {colored} / 해상도 {c.get('upscale', 0)}회]"


def add_history_entry(label: str, image_bytes: bytes, note: Optional[str] = None) -> None:
    r = ensure_restoration_state()
    entry = {
        "label": label,
        "bytes": image_bytes,
        "status": dict(r["counts"]),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "file_name": r.get("file_name"),
        "note": note,
    }
    r["history"].append(entry)
    r["current_bytes"] = image_bytes


def reset_restoration(upload_digest: str, original_bytes: bytes, description: str, file_name: str) -> None:
    r = ensure_restoration_state()
    r.update({
        "upload_digest": upload_digest,
        "original_bytes": original_bytes,
        "description": description,
        "current_bytes": original_bytes,
        "counts": {"color": 0, "upscale": 0, "story": 0},
        "history": [],
        "story": None,
        "file_name": file_name,
    })

# ---------- 공통 ----------
def can_run_operation(op: str, allow_repeat: bool) -> bool:
    r = ensure_restoration_state()
    cnt = r["counts"].get(op, 0)
    return (cnt < 3) if allow_repeat else (cnt == 0)

# ---------- 버튼 액션 ----------
def run_colorize() -> None:
    """업로드 직후 자동 1회만 사용 (흑백 선택 시). 실제 DeOldify 채색 실행."""
    allow_repeat = st.session_state.get("allow_repeat", False)
    if not can_run_operation("color", allow_repeat):
        return

    r = ensure_restoration_state()
    data = r.get("current_bytes")
    if not data:
        st.warning("업로드된 이미지가 없습니다.")
        return

    try:
        # 업로드 바이트 → 임시 JPEG 경로
        src_path = _save_uploaded_to_temp(data)

        # render_factor는 필요에 따라 세션/슬라이더 값으로 바꿔도 됨
        rf = 35
        colorizer = load_colorizer(render_factor=rf)  # 캐시된 모델 로드
        out_pil = _run_colorization(
            vis=colorizer,
            src_path=src_path,
            render_factor=rf,
            results_dir=Path("./result_images")
        )

        # 상태/히스토리 갱신
        r["counts"]["color"] += 1
        r["story"] = None
        add_history_entry(
            "컬러화",
            image_to_bytes(out_pil, fmt="JPEG", quality=92),
            note="DeOldify 색채 복원"
        )

    except Exception as e:
        st.error(f"채색 실패: {e}")


def run_upscale() -> None:
    """
    [REPLACE] 해상도 업 버튼 동작:
    - 가능하면 BSRGAN(x2)로 업스케일
    - 실패(가중치 없음/임포트 실패 등) 시 LANCZOS 폴백
    - 히스토리에 '해상도 업(BSRGAN)'으로 기록
    """
    allow_repeat = st.session_state.get("allow_repeat", False)
    r = ensure_restoration_state()
    if not r.get("current_bytes"):
        st.warning("업로드된 이미지가 없습니다.")
        return

    src = image_from_bytes(r["current_bytes"])

    # 더 키울 수 없는 크기면 빠르게 리턴(너의 안전 한계 로직 유지)
    if not can_upscale_more_image(src):
        st.info("더 이상 확대할 수 없는 크기입니다. (한계: 긴 변 ≤ %dpx, 총 픽셀 ≤ %d)" % (MAX_LONG_SIDE, MAX_PIXELS))
        return

    if not can_run_operation("upscale", allow_repeat):
        return

    try:
        # 우선 BSRGAN 시도
        with st.spinner("BSRGAN(⚙️ BSRGAN)으로 해상도를 올리는 중..."):
            out = upscale_with_bsrgan(src)
        note = f"{BSRGAN_MODEL_NAME} 적용"
    except Exception as e:
        # 문제가 있으면 PIL LANCZOS로 폴백(사용자 경험 지키기)
        st.warning(f"BSRGAN 업스케일 실패: {e}\n→ LANCZOS 업스케일로 대체합니다.")
        out = upscale_image(src)
        note = "LANCZOS 폴백"

    r["counts"]["upscale"] += 1
    r["story"] = None
    add_history_entry("해상도 업(BSRGAN)", image_to_bytes(out, fmt="JPEG", quality=90), note=note)


# ---------- 스토리 ----------
def run_story_generation():
    r = ensure_restoration_state()
    if not r.get("current_bytes"):
        return None

    pil_img = Image.open(io.BytesIO(r["current_bytes"])).convert("RGB")
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    pil_img.save(tmp_file.name, format="JPEG", quality=90)

    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a helpful assistant."}]
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": tmp_file.name},
                {"type": "text", "text": f"해당 이미지에 대한 간략한 설명 : ({r.get('description', '')})"
                                         f"치매 증상 완화를 위해, 꼭 300자를 안채워도 되니까. 한국어로 단편적인 스토리를 생성해줘"}
            ]
        }
    ]
    pipe = load_model()
    output = pipe(text=messages, max_new_tokens=350)
    return output[0]["generated_text"][-1]["content"]


# ---------- 섹션 CSS ----------
st.markdown(
    """
    <style>
    .col-title { text-align:center; margin:0 0 10px; }
    .img-cap { text-align:center; color:#6b7280; font-size:0.9rem; margin-top:6px; }
    .history-row { display:flex; gap:16px; overflow-x:auto; padding:4px 2px; }
    .history-card { flex:0 0 auto; width:280px; border:1px solid #e5e7eb; border-radius:12px; padding:8px; background:#fff; }
    .history-card img { width:100%; border-radius:8px; display:block; }
    .history-title { font-weight:700; font-size:0.95rem; margin:6px 0 2px; }
    .history-meta { color:#6b7280; font-size:0.8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Busy overlay ----------
_busy_ph = st.empty()
st.markdown("""
<style>
body.busy, body.busy * { cursor: progress !important; }
#busy-mask {
  position: fixed; inset: 0;
  background: rgba(255,255,255,.65);
  backdrop-filter: saturate(1.1) blur(2px);
  display: flex; align-items: center; justify-content: center;
  z-index: 9999;
}
#busy-mask .box { display:flex; flex-direction:column; align-items:center; }
#busy-mask .ring {
  width: 56px; height: 56px; border-radius: 999px;
  border: 4px solid #f9a8d4; border-top-color:#ec4899;
  animation: busy-rot .9s linear infinite;
}
#busy-mask .msg { margin-top: 10px; font-weight: 700; color:#ec4899; }
@keyframes busy-rot { to { transform: rotate(360deg); } }
</style>
""", unsafe_allow_html=True)


def busy_on(msg: str = "처리 중…"):
    _busy_ph.markdown(
        f"""
        <div id="busy-mask">
          <div class="box">
            <div class="ring"></div>
            <div class="msg">{msg}</div>
          </div>
        </div>
        <script>document.body.classList.add('busy');</script>
        """,
        unsafe_allow_html=True,
    )


def busy_off():
    _busy_ph.empty()
    st.markdown("<script>document.body.classList.remove('busy');</script>", unsafe_allow_html=True)


# ---------- 앵커 & 제목 ----------
st.markdown("<div id='restore-app'></div>", unsafe_allow_html=True)
st.markdown("<div style='height: 10rem'></div>", unsafe_allow_html=True)
st.markdown(
    """
    <h1 style="text-align: center; margin-top: 0;">
        📌 사진 복원 + 스토리 생성
    </h1>
    """,
    unsafe_allow_html=True
)
# ---------- 업로드 ----------
col_title, col_btn = st.columns([6, 1])  # 왼쪽 넓게, 오른쪽 좁게
with col_title:
    st.subheader("1. 사진 업로드")
with col_btn:
    if st.button("초기화", key="btn_reset", use_container_width=True):
        if "restoration" in st.session_state:
            del st.session_state["restoration"]   # 복원 상태만 초기화 (로그인 유지)
        st.success("사진 복원 세션이 초기화되었습니다.")
        st.rerun()   # ✅ 최신 Streamlit에서 사용

rstate = ensure_restoration_state()

description = st.text_input(
    "사진에 대한 간단한 설명",
    key="photo_description",
    placeholder="예: 1970년대 외할아버지의 결혼식"
)

photo_type = st.radio(
    "사진 유형을 선택하세요",
    options=["흑백(컬러화 필요)", "컬러(그대로 복원)"],
    index=0,
    key="photo_type_choice",
    horizontal=True,
    help="흑백 사진이면 업로드 직후 1회 자동 컬러화합니다."
)

uploaded_file = st.file_uploader(
    "이미지 업로드",
    type=["png", "jpg", "jpeg", "webp"],
    key=f"uploader_{st.session_state['uploader_key']}",  # ← 중요 포인트
    accept_multiple_files=False,  # 다중이면 True로, 아래 처리도 리스트 기준으로
)

if uploaded_file is not None:
    st.session_state["uploaded_file"] = uploaded_file
    file_bytes = uploaded_file.getvalue()
    digest = hashlib.sha1(file_bytes).hexdigest()
    if rstate["upload_digest"] != digest:
        reset_restoration(digest, file_bytes, description or "", uploaded_file.name)
        ensure_restoration_state()["current_bytes"] = file_bytes

        # ✅ 업로드 직후 자동 컬러화 (흑백 선택 시 1회)
        if photo_type.startswith("흑백"):
            try:
                run_colorize()
                st.success("흑백 사진으로 선택되어 컬러화를 1회 적용했습니다.")
            except Exception as e:
                st.warning(f"자동 컬러화 중 문제가 발생했습니다: {e}")
    else:
        rstate["description"] = description or rstate.get("description", "")

# ---------- 옵션 ----------
allow_repeat = st.checkbox("고급 옵션(실험적) - 동일 작업 반복 허용 (최대 3회)", key="allow_repeat")
if allow_repeat:
    st.warning("⚠ 동일 작업 반복은 처리 시간이 길어지거나 이미지 품질에 영향을 줄 수 있습니다.")

if rstate["original_bytes"] is None:
    st.info("사진을 업로드하면 복원 옵션이 활성화됩니다.")
else:
    st.subheader("2. 복원 옵션")
    c1, c2 = st.columns(2)

    with c1:
        # 다음 업스케일 가능 여부 계산
        cur_img = image_from_bytes(rstate["current_bytes"])
        can_more = can_upscale_more_image(cur_img)
        can_up = can_run_operation("upscale", allow_repeat) and can_more
        label = "해상도 업" if can_more else "해상도 업(한계 도달)"
        if st.button(label, key="btn_upscale", use_container_width=True, disabled=not can_up):
            run_upscale()

        # 힌트: 현재 크기 / 다음 예상 크기
        w, h = cur_img.size
        tw, th = _bounded_next_size(w, h, 2.0)
        st.caption(f"현재: {w}×{h}px · 다음 예상: {tw}×{th}px (한계: 긴 변 ≤ {MAX_LONG_SIDE}px, 총 픽셀 ≤ {MAX_PIXELS:,})")

    with c2:
        if st.button("스토리 생성", key="btn_story", use_container_width=True):
            story_text = run_story_generation()
            if story_text:
                rstate["story"] = {"text": story_text}

    st.divider()
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("<h3 class='col-title'>원본 이미지</h3>", unsafe_allow_html=True)
        st.image(rstate["original_bytes"], use_container_width=True)
        st.markdown(f"<div class='img-cap'>{format_status({'color': 0, 'upscale': 0})}</div>", unsafe_allow_html=True)

    with col_b:
        st.markdown("<h3 class='col-title'>복원 결과</h3>", unsafe_allow_html=True)
        if rstate["history"]:
            latest = rstate["history"][-1]
            st.image(latest["bytes"], use_container_width=True, caption=latest["label"])
            st.markdown(f"<div class='img-cap'>{format_status(latest['status'])}</div>", unsafe_allow_html=True)
            if latest.get("note"):
                st.markdown(f"*{latest['note']}*")
        else:
            st.info("아직 수행된 복원 작업이 없습니다.")

    # ---------- 전체 작업 히스토리 ----------
    if len(rstate["history"]) > 1:
        with st.expander("전체 작업 히스토리"):
            groups: Dict[str, list] = {}
            for e in rstate["history"]:
                fname = e.get("file_name") or rstate.get("file_name") or "현재 업로드"
                groups.setdefault(fname, []).append(e)

            for fname, entries in groups.items():
                st.markdown(f"**{fname}**")
                cards_html = []
                for e in entries:
                    # 썸네일만 경량 표시
                    im = image_from_bytes(e["bytes"])
                    im_th_w = 512
                    k = min(1.0, im_th_w / max(1, im.width))
                    im_th = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
                    b64 = base64.b64encode(image_to_bytes(im_th, fmt="JPEG", quality=85)).decode("ascii")
                    uri = f"data:image/jpeg;base64,{b64}"
                    title = e["label"]
                    meta = f"{e['timestamp']} · {format_status(e['status'])}"
                    card = ('<div class="history-card">'
                            f'<img src="{uri}" alt="{title}"/>'
                            f'<div class="history-title">{title}</div>'
                            f'<div class="history-meta">{meta}</div>'
                            '</div>')
                    cards_html.append(card)
                row_html = "<div class='history-row'>" + "".join(cards_html) + "</div>"
                st.markdown(row_html, unsafe_allow_html=True)

    # ---------- 스토리 ----------
    if rstate.get("story"):
        info = rstate["story"]
        story_text = (info.get("text") or "").strip()

        st.markdown(f'<div id="story-bottom"></div>', unsafe_allow_html=True)

        import time

        orig_bytes = rstate["original_bytes"]
        last_bytes = (rstate["history"][-1]["bytes"] if rstate["history"] else rstate["current_bytes"] or orig_bytes)

        b64_orig = base64.b64encode(orig_bytes).decode("ascii")
        b64_last = base64.b64encode(last_bytes).decode("ascii")
        fname = (rstate.get("file_name") or "image").rsplit("/", 1)[-1]
        dn_orig = f"original_{fname}".replace(" ", "_") + ".jpg"
        dn_last = f"restored_{fname}".replace(" ", "_") + ".jpg"

        # ❌ 중복 생성 제거 → run_story_generation() 안 씀
        # story_text = run_story_generation()

        story_html = story_text.replace("\n", "<br>")

        lane_html = f"""
        <style>
          .story-lane {{
            display:flex; gap:16px; align-items:flex-start; margin-top:8px;
            overflow-x:auto; padding:8px 2px;
          }}
          .story-card, .story-img {{
            border:1px solid #e5e7eb; border-radius:12px; background:#111111;
          }}
          .story-card {{
            flex: 1 1 50%; padding:14px; min-width: 320px; white-space:pre-wrap; line-height:1.6;
          }}
          .story-img {{
            flex: 0 0 340px; text-decoration:none; color:inherit; padding:10px; text-align:center;
          }}
          .story-img img {{ width:100%; border-radius:8px; display:block; }}
          .story-img .dl {{ margin-top:6px; font-size:.9rem; color:#6b7280; }}
        </style>

        <div class="story-lane">
          <div class="story-card">{story_html}</div>
          <a class="story-img" href="data:image/jpeg;base64,{b64_orig}" download="{dn_orig}">
            <img src="data:image/jpeg;base64,{b64_orig}" alt="원본 이미지"/>
            <div class="dl">원본 다운로드</div>
          </a>
          <a class="story-img" href="data:image/jpeg;base64,{b64_last}" download="{dn_last}">
            <img src="data:image/jpeg;base64,{b64_last}" alt="복원 이미지"/>
            <div class="dl">복원본 다운로드</div>
          </a>
        </div>
        """
        st.markdown(lane_html, unsafe_allow_html=True)

        # 🔊 스토리 재생 버튼 (스토리 타이틀 옆에 두려면 여기서 처리해도 됨)
        hl, hr = st.columns([0.88, 0.12])
        with hl:
            st.subheader("스토리")
        with hr:
            play_clicked = st.button("🔊 재생", key="play_story")

        if play_clicked:
            with st.spinner("🎙️ 음성 합성 중..."):
                try:
                    voice_name = st.session_state.get("tts_voice", "Kore")
                    wav_bytes = tts_synthesize_to_wav(story_text, voice_name=voice_name)
                    rstate["story"]["tts_wav"] = wav_bytes
                except Exception as e:
                    st.error(f"TTS 합성 실패: {e}")

        if rstate["story"].get("tts_wav"):
            st.audio(rstate["story"]["tts_wav"], format="audio/wav")

        with st.expander("🎛️ 음성 설정", expanded=False):
            voice_pick = st.selectbox("음성", ["Kore", "Puck", "Leda", "Zephyr"], index=0)
            if st.button("설정 적용", key="save_tts_voice"):
                st.session_state["tts_voice"] = voice_pick
                st.success(f"음성: {voice_pick} 적용됨")

if st.session_state.get("scroll_to_story"):
    st.markdown("""
    <script>
      const t = document.getElementById('story-bottom');
      if (t) t.scrollIntoView({behavior:'smooth', block:'start'});
    </script>
    """, unsafe_allow_html=True)
    st.session_state["scroll_to_story"] = False

st.markdown("---")
st.caption("*DeOldify(컬러화), BSRGAN(업스케일) 등 실제 모델 연동은 추후 교체 지점입니다. 현재는 샘플 필터입니다.*")
st.markdown("<div style='height: 15rem'></div>", unsafe_allow_html=True)

# =====================[ 추가 블록 끝 ]====================
st.markdown("<div id='#c33b860f'></div>", unsafe_allow_html=True)
# =====================[ 추가 블록 끝 ]====================
st.markdown("<div id='#c33b860f'></div>", unsafe_allow_html=True)
