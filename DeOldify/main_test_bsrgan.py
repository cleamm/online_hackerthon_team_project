import os.path
import torch
from utils import utils_image as util
# from utils import utils_model
from models.network_rrdbnet import RRDBNet as net

"""
Spyder (Python 3.6-3.7)
PyTorch 1.4.0-1.8.1
Windows 10 or Linux
Kai Zhang (cskaizhang@gmail.com)
github: https://github.com/cszn/BSRGAN
        https://github.com/cszn/KAIR
If you have any question, please feel free to contact with me.
Kai Zhang (e-mail: cskaizhang@gmail.com)
by Kai Zhang ( March/2020 --> March/2021 --> )
This work was previously submitted to CVPR2021.

# --------------------------------------------
@inproceedings{zhang2021designing,
  title={Designing a Practical Degradation Model for Deep Blind Image Super-Resolution},
  author={Zhang, Kai and Liang, Jingyun and Van Gool, Luc and Timofte, Radu},
  booktitle={arxiv},
  year={2021}
}
# --------------------------------------------
"""

def main():
    testsets = 'testsets'       # fixed, set path of testsets
    testset_Ls = ['RealSRSet']  # ['RealSRSet','DPED']

    # model_names = ['RRDB','ESRGAN','FSSR_DPED','FSSR_JPEG','RealSR_DPED','RealSR_JPEG']
    # model_name = 'BSRGAN'    # 'BSRGANx2' for scale factor 2
    model_name = 'BSRGANx2'    # 'BSRGANx2' for scale factor 2

    save_results = True
    sf = 2 if 'BSRGANx2' in model_name else 4
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # for model_name in model_names:
    model_path = os.path.join('model_zoo', model_name+'.pth')          # set model path
    print('{:>16s} : {:s}'.format('Model Name', model_name))

    # torch.cuda.set_device(0)      # set GPU ID
    print('{:>16s} : {:<d}'.format('GPU ID', torch.cuda.current_device()))
    torch.cuda.empty_cache()

    # --------------------------------
    # define network and load model
    # --------------------------------
    model = net(in_nc=3, out_nc=3, nf=64, nb=23, gc=32, sf=sf)  # define network

    model.load_state_dict(torch.load(model_path), strict=True)
    model.eval()
    for k, v in model.named_parameters():
        v.requires_grad = False
    model = model.to(device)
    torch.cuda.empty_cache()

    for testset_L in testset_Ls:
        L_path = os.path.join(testsets, testset_L)
        E_path = os.path.join(testsets, testset_L+'_results_x'+str(sf))
        util.mkdir(E_path)

        print('{:>16s} : {:s}'.format('Input Path', L_path))
        print('{:>16s} : {:s}'.format('Output Path', E_path))

        for idx, img in enumerate(util.get_image_paths(L_path)):
            # --------------------------------
            # (1) img_L
            # --------------------------------
            img_name, ext = os.path.splitext(os.path.basename(img))
            print('{:->4d} --> {:<s} --> x{:<d}--> {:<s}'.format(idx, model_name, sf, img_name+ext))

            img_L = util.imread_uint(img, n_channels=3)
            img_L = util.uint2tensor4(img_L)
            img_L = img_L.to(device)
            # --------------------------------
            # (2) inference
            # --------------------------------
            img_E = model(img_L)
            # --------------------------------
            # (3) img_E
            # --------------------------------
            img_E = util.tensor2uint(img_E)
            if save_results:
                util.imsave(img_E, os.path.join(E_path, img_name+'_'+model_name+'.png'))


if __name__ == '__main__':
    main()
