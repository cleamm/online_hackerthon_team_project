project

- 팀장: 최동현
- 팀원: 손동빈, 장용원, 곽도현, 김승주

1. 웹 연동 및 서버 연결 작업: 손동빈
2. 프로젝트기획 및 프레젠테이션 준비: 곽도현, 김승주
3. 모델링 및 모델 성능 테스트, 발표 및 시연, 전체 감독: 최동현
4. 자연어 및 이미지 연계 처리 작업: 장용원

install Package
name: deoldify
channels:
- fastai
- conda-forge
- defaults
dependencies:
- pip
- fastai=1.0.60
- mkl=2024.0
- python=3.10
- pytorch::pytorch=1.11.0
- pytorch::torchvision
- pytorch::torchaudio
- tensorboardX
- jupyterlab
- pillow>=9.0.0
- ipywidgets
- ffmpeg
- pip:
    - ffmpeg-python
    - opencv-python>=4.2.0.32
    - wandb
    - yt-dlp
