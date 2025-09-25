from DeOldify.deoldify.visualize import get_image_colorizer     # DeOldify 모델
from DeOldify.utils import utils_image as util
from models.network_rrdbnet import RRDBNet as net
import os.path as osp
import torch

'''

def main():
    testsets = 'result_images' # 이미지 복원을 한 결과를 가져와서 다시 변환 진행
    testset_Ls = ['RealSRSet']  # ['RealSRSet','DPED']

    # model_names = ['RRDB','ESRGAN','FSSR_DPED','FSSR_JPEG','RealSR_DPED','RealSR_JPEG']
    model_name = 'BSRGANx2'    # 'BSRGANx2' for scale factor 2

    save_results = True
    sf = 2 if 'BSRGANx2' in model_name else 4 # 일반 bsrgan이라면 4값으로 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # for model_name in model_names:
    model_path = osp.join('../models', model_name + '.pth')          # set model path
    print('{:>16s} : {:s}'.format('Model Name', model_name))

    # GPU설정
    print('{:>16s} : {:<d}'.format('GPU ID', torch.cuda.current_device()))
    torch.cuda.empty_cache()

    model = net(in_nc=3, out_nc=3, nf=64, nb=23, gc=32, sf=sf) # 모델 설정

    model.load_state_dict(torch.load(model_path), strict=True)
    model.eval()
    for k, v in model.named_parameters(): # 프리징
        v.requires_grad = False
    model = model.to(device)                        # --------> mps
    torch.cuda.empty_cache()

    L_path = osp.join(testsets)
    E_path = osp.join(testsets, testsets+'_results_x'+str(sf))
    util.mkdir(E_path)
    print('{:>16s} : {:s}'.format('Input Path', L_path))
    print('{:>16s} : {:s}'.format('Output Path', E_path))
    for idx, img in enumerate(util.get_image_paths(L_path)):
        img_name, ext = osp.splitext(osp.basename(img))
        print('{:->4d} --> {:<s} --> x{:<d}--> {:<s}'.format(idx, model_name, sf, img_name+ext))
        img_L = util.imread_uint(img, n_channels=3)
        img_L = util.uint2tensor4(img_L)
        img_L = img_L.to(device)
        # 추론
        img_E = model(img_L)
        img_E = util.tensor2uint(img_E)
        if save_results:
            util.imsave(img_E, osp.join(E_path, img_name+'_'+model_name+'.png'))
'''

render_factor=35
vis = get_image_colorizer(render_factor=render_factor)  # 모델 로드까지의 기능

# # 실제 기능 작동
vis.plot_transformed_image("./gray_img.jpg", render_factor=45) # , compare=True




