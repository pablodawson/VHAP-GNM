# 
# Toyota Motor Europe NV/SA and its affiliated companies retain all intellectual 
# property and proprietary rights in and to this software and related documentation. 
# Any commercial use, reproduction, disclosure or distribution of this software and 
# related documentation without an express license agreement from Toyota Motor Europe NV/SA 
# is strictly prohibited.
#


import math
from typing import Optional, Literal, Dict, List
from glob import glob
import concurrent.futures
import multiprocessing
from copy import deepcopy
import yaml
import json
import tyro
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision
# from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

from vhap_gnm.config.base import DataConfig, ModelConfig, import_module
from vhap_gnm.data.nerf_dataset import NeRFDataset
from vhap_gnm.model.gnm import GnmHead
from vhap_gnm.util.mesh import get_obj_content
from vhap_gnm.util.render_nvdiffrast import NVDiffRenderer

# to prevent "OSError: [Errno 24] Too many open files"
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')


max_threads = min(multiprocessing.cpu_count(), 8)
IMAGE_SUFFIX = "jpg"  # export images (main's --image-format); masks stay PNG


class Writer:
    """Background file writes (PNG / JPEG encoding) that overlap with the next frames' work, at most a few batches
    in flight. Replaces a thread pool rebuilt and drained every max_threads frames."""

    def __init__(self):
        self.pool = concurrent.futures.ThreadPoolExecutor(max_threads)
        self.pending = []

    def submit(self, path2data):
        self.pending.append(self.pool.submit(write_data, path2data))
        if len(self.pending) > 4 * max_threads:
            done = self.pending[:max_threads]
            for f in done:
                f.result()  # re-raise write errors here
            self.pending = self.pending[max_threads:]

    def close(self):
        for f in self.pending:
            f.result()
        self.pool.shutdown()


class NeRFDatasetWriter:
    def __init__(self, cfg_data: DataConfig, tgt_folder: Path, subset:Optional[str]=None, scale_factor: Optional[float]=None, background_color: Optional[str]=None):
        self.cfg_data = cfg_data
        self.tgt_folder = tgt_folder

        print("==== Config: data ====")
        print(tyro.to_yaml(cfg_data))

        cfg_data.target_extrinsic_type = 'c2w'
        cfg_data.background_color = 'white'
        cfg_data.use_alpha_map = True
        dataset = import_module(cfg_data._target)(cfg=cfg_data, batchify_all_views=False)
        self.dataloader = DataLoader(dataset, shuffle=False, batch_size=None, collate_fn=lambda x: x, num_workers=min(multiprocessing.cpu_count(), 8))

    def write(self):
        if not self.tgt_folder.exists():
            self.tgt_folder.mkdir(parents=True)
        
        db = {
            "frames": [],
        }
        
        print(f"Writing images to {self.tgt_folder}")
        writer = Writer()
        timestep_indices = set()
        camera_indices = set()
        for i, item in tqdm(enumerate(self.dataloader), total=len(self.dataloader)):
            # print(item.keys())

            timestep_indices.add(item['timestep_index'])
            camera_indices.add(item['camera_index'])

            extrinsic = item['extrinsic']
            transform_matrix = torch.cat([extrinsic, torch.tensor([[0,0,0,1]])], dim=0).numpy()

            intrinsic = item['intrinsic'].double().numpy()

            cx = intrinsic[0, 2]
            cy = intrinsic[1, 2]
            fl_x = intrinsic[0, 0]
            fl_y = intrinsic[1, 1]
            h = item['rgb'].shape[0]
            w = item['rgb'].shape[1]
            angle_x = math.atan(w / (fl_x * 2)) * 2
            angle_y = math.atan(h / (fl_y * 2)) * 2

            frame_item = {
                "timestep_index": item['timestep_index'],
                "timestep_index_original": item['timestep_index_original'],
                "timestep_id": item['timestep_id'],
                "camera_index": item['camera_index'],
                "camera_id": item['camera_id'],

                "cx": cx,
                "cy": cy,
                "fl_x": fl_x,
                "fl_y": fl_y,
                "h": h,
                "w": w,
                "camera_angle_x": angle_x,
                "camera_angle_y": angle_y,
                
                "transform_matrix": transform_matrix.tolist(),

                "file_path": f"images/{item['timestep_index']:05d}_{item['camera_index']:02d}.{IMAGE_SUFFIX}",
            }

            path2data = {
                str(self.tgt_folder / frame_item['file_path']): item['rgb'],
            }

            if 'alpha_map' in item:
                frame_item['fg_mask_path'] = f"fg_masks/{item['timestep_index']:05d}_{item['camera_index']:02d}.png"
                path2data[str(self.tgt_folder / frame_item['fg_mask_path'])] = item['alpha_map']

            db['frames'].append(frame_item)
            writer.submit(path2data)
        writer.close()
            
        # add shared intrinsic parameters to be compatible with other nerf libraries
        db.update({
            "cx": cx,
            "cy": cy,
            "fl_x": fl_x,
            "fl_y": fl_y,
            "h": h,
            "w": w,
            "camera_angle_x": angle_x,
            "camera_angle_y": angle_y
        })

        # add indices to ease filtering
        db['timestep_indices'] = sorted(list(timestep_indices))
        db['camera_indices'] = sorted(list(camera_indices))
        
        write_json(db, self.tgt_folder)
        write_json(db, self.tgt_folder, division='backup')


class TrackedGNMDatasetWriter:
    def __init__(self, cfg_model: ModelConfig, src_folder: Path, tgt_folder: Path, mode: Literal['mesh', 'param'], epoch: int = -1):
        print("---- Config: model ----")
        print(tyro.to_yaml(cfg_model))

        self.cfg_model = cfg_model
        self.src_folder = src_folder
        self.tgt_folder = tgt_folder
        self.mode = mode

        db_backup_path = tgt_folder / "transforms_backup.json"
        assert db_backup_path.exists(), f"Could not find {db_backup_path}"
        print(f"Loading database from: {db_backup_path}")
        self.db = json.load(open(db_backup_path, "r"))
        
        paths = [Path(p) for p in glob(str(src_folder / "tracked_gnm_params*.npz"))]
        epochs = [int(p.stem.split('_')[-1]) for p in paths]
        if epoch == -1:
            index = np.argmax(epochs)
        else:
            index = epochs.index(epoch)
        gnm_params_path = paths[index]

        assert gnm_params_path.exists(), f"Could not find {gnm_params_path}"
        print(f"Loading GNM parameters from: {gnm_params_path}")
        self.gnm_params = dict(np.load(gnm_params_path))

        if "focal_length" in self.gnm_params:
            self.focal_length = self.gnm_params['focal_length'].item()
        else:
            self.focal_length = None

        # Relocate the head meshes to the origin and return the transformation matrix to modify camera poses.
        self.M = self.relocate_head_meshes(self.gnm_params)

        print("Initializing GNM model...")
        self.head_model = GnmHead()
    
    def relocate_head_meshes(self, gnm_param):
        """ Relocate the head meshes to the origin and return the transformation matrix to modify camera poses. """
        # Rs = torch.tensor(gnm_param['rotation'])
        Ts = torch.tensor(gnm_param['translation'])

        # R_mean = axis_angle_to_matrix(Rs.mean(0))
        T_mean = Ts.mean(0)
        M = torch.eye(4)
        # M[:3, :3] = R_mean.transpose(-1, -2)
        M[:3, 3] = -T_mean
        
        # gnm_param['rotation'] = (matrix_to_axis_angle(M[None, :3, :3] @ axis_angle_to_matrix(Rs))).numpy()
        gnm_param['translation'] = (M[:3, 3] + Ts).numpy()
        return M.numpy()

    def replace_cam_params(self, item):
        c2w = np.eye(4)
        c2w[2, 3] = 1  # place the camera at (0, 0, 1) in the world coordinate by default
        item['transform_matrix'] = c2w

        h = item['h']
        w = item['w']
        fl_x = self.focal_length * max(h, w)
        fl_y = self.focal_length * max(h, w)
        angle_x = math.atan(w / (fl_x * 2)) * 2
        angle_y = math.atan(h / (fl_y * 2)) * 2

        item.update({
            "cx": w / 2,
            "cy": h / 2,
            "fl_x": fl_x,
            "fl_y": fl_y,
            "camera_angle_x": angle_x,
            "camera_angle_y": angle_y,
            
            "transform_matrix": c2w.tolist(),
        })

    def write(self):
        if self.mode == 'mesh':
            self.write_canonical_mesh()
            indices = self.db['timestep_indices']
            verts = infer_gnm_params(self.head_model, self.gnm_params, indices)

            print(f"Writing GNM expressions and meshes to: {self.tgt_folder}")
        elif self.mode == 'param':
            self.write_canonical_gnm_param()
            print(f"Writing GNM parameters to: {self.tgt_folder}")
        
        saved = [False] * len(self.db['timestep_indices'])  # avoid writing the same mesh multiple times
        num_processes = multiprocessing.cpu_count()
        worker_args = []
        for i, frame in tqdm(enumerate(self.db['frames']), total=len(self.db['frames'])):
            if self.focal_length is not None:
                self.replace_cam_params(frame)
            # modify the camera extrinsics to place the tracked head at the origin
            frame['transform_matrix'] = (self.M @ np.array(frame['transform_matrix'])).tolist()

            ti_orig = frame['timestep_index_original']  # use ti_orig when loading GNM parameters
            ti = frame['timestep_index']  # use ti when saving files

            # write GNM mesh or parameters
            if self.mode == 'mesh':
                frame['exp_path'] = f"gnm/exp/{ti:05d}.txt"
                frame['mesh_path'] = f"meshes/{ti:05d}.obj"
                if not saved[ti]:
                    worker_args.append([self.tgt_folder, frame['exp_path'], self.gnm_params['expr'][ti_orig], frame['mesh_path'], verts[ti_orig], self.head_model.faces])
                    saved[ti] = True
                    func = self.write_expr_and_mesh
            elif self.mode == 'param':
                frame['gnm_param_path'] = f"gnm_param/{ti:05d}.npz"
                if not saved[ti]:
                    worker_args.append([self.tgt_folder, frame['gnm_param_path'], self.gnm_params, ti_orig])
                    saved[ti] = True
                    func = self.write_gnm_param
            #--- no multiprocessing
            if len(worker_args) > 0:
                func(*worker_args.pop())
            #--- multiprocessing
            # if len(worker_args) == num_processes or i == len(self.db['frames'])-1:
            #     pool = multiprocessing.Pool(processes=num_processes)
            #     pool.starmap(func, worker_args)
            #     pool.close()
            #     pool.join()
            #     worker_args = []

        write_json(self.db, self.tgt_folder)
        write_json(self.db, self.tgt_folder, division='backup_gnm')
    
    def write_canonical_mesh(self):
        print(f"Inferencing GNM in the canonical space...")
        if 'static_offset' in self.gnm_params:
            static_offset = torch.tensor(self.gnm_params['static_offset'])
        else:
            static_offset = None
        with torch.no_grad():
            verts = self.head_model(
                torch.tensor(self.gnm_params['identity'])[None, ...],
                torch.zeros(*self.gnm_params['expr'][:1].shape),
                torch.zeros(*self.gnm_params['rotation'][:1].shape),
                torch.zeros(*self.gnm_params['head_pose'][:1].shape),
                torch.zeros(*self.gnm_params['eyes_pose'][:1].shape),
                torch.zeros(*self.gnm_params['translation'][:1].shape),
                return_landmarks=False,
                static_offset=static_offset,
            )

        cano_mesh_path = self.tgt_folder / 'canonical.obj'
        print(f"Writing canonical mesh to: {cano_mesh_path}")
        obj_data = get_obj_content(verts[0], self.head_model.faces)
        write_data({cano_mesh_path: obj_data})
    
    @staticmethod
    def write_expr_and_mesh(tgt_folder, exp_path, expr, mesh_path, verts, faces):
        path2data = {}

        expr_data = '\n'.join([str(n) for n in expr])
        path2data[tgt_folder / exp_path] = expr_data

        obj_data = get_obj_content(verts, faces)
        path2data[tgt_folder / mesh_path] = obj_data
        write_data(path2data)
    
    def write_canonical_gnm_param(self):
        gnm_param = {
            'translation': np.zeros_like(self.gnm_params['translation'][:1]),
            'rotation': np.zeros_like(self.gnm_params['rotation'][:1]),
            'head_pose': np.zeros_like(self.gnm_params['head_pose'][:1]),
            'eyes_pose': np.zeros_like(self.gnm_params['eyes_pose'][:1]),
            'identity': self.gnm_params['identity'],
            'expr': np.zeros_like(self.gnm_params['expr'][:1]),
        }
        if 'static_offset' in self.gnm_params:
            gnm_param['static_offset'] = self.gnm_params['static_offset']

        cano_gnm_param_path = self.tgt_folder / 'canonical_gnm_param.npz'
        print(f"Writing canonical GNM parameters to: {cano_gnm_param_path}")
        write_data({cano_gnm_param_path: gnm_param})

    @staticmethod
    def write_gnm_param(tgt_folder, gnm_param_path, gnm_params, tid):
        params = {
            'translation': gnm_params['translation'][[tid]],
            'rotation': gnm_params['rotation'][[tid]],
            'head_pose': gnm_params['head_pose'][[tid]],
            'eyes_pose': gnm_params['eyes_pose'][[tid]],
            'identity': gnm_params['identity'],
            'expr': gnm_params['expr'][[tid]],
        }

        if 'static_offset' in gnm_params:
            params['static_offset'] = gnm_params['static_offset']
        if 'dynamic_offset' in gnm_params:
            params['dynamic_offset'] = gnm_params['dynamic_offset'][[tid]]

        path2data = {tgt_folder / gnm_param_path: params}
        write_data(path2data)

class MaskFromGNM:
    def __init__(self, cfg_data: DataConfig, cfg_model: ModelConfig, tgt_folder, background_color: str) -> None:
        background_color = cfg_data.background_color if background_color is None else background_color
        if background_color == 'white':
            self.background_tensor = torch.tensor([255, 255, 255]).byte()
        elif background_color == 'black':
            self.background_tensor = torch.tensor([0, 0, 0]).byte()
        else:
            raise ValueError(f"Unknown background color: {background_color}")

        dataset = NeRFDataset(
            root_folder=tgt_folder,
            division=None,
            camera_convention_conversion=None,
            target_extrinsic_type='w2c',
            use_fg_mask=True,
            use_gnm_param=True,
        )
        self.dataloader = DataLoader(dataset, shuffle=False, batch_size=None, collate_fn=None, num_workers=min(multiprocessing.cpu_count(), 8))

        self.head_model = GnmHead().cuda()  # GNM runs on CUDA (vhap_gnm.model.gnm's device patches)

        self.mesh_renderer = NVDiffRenderer(use_opengl=False)

    @torch.no_grad()
    def write(self):
        t2verts = {}
        writer = Writer()
        print(f"Generating masks from GNM...")
        for i, frame in enumerate(tqdm(self.dataloader)):

            # get GNM vertices
            timestep = frame['timestep_index']
            if timestep not in t2verts:
                t2verts[timestep] = infer_gnm_params(self.head_model, frame['gnm_param'], [0])
            verts = t2verts[timestep]

            # render to get forground mask
            RT = frame['extrinsics'].cuda()[None]
            K = frame['intrinsics'].cuda()[None]
            h = frame['image_height']
            w = frame['image_width']

            # mask = self.get_mask(verts, RT, K, h, w)
            mask = self.get_mask_tilted_line(verts, RT, K, h, w)

            # edit the image and mask with dilated head mask
            img = frame['image'].cuda()
            img = img * mask[:, :, None] + self.background_tensor.cuda()[None, None, :] * (1-mask)[:, :, None]

            # overwrite the original images
            path2data = {
                str(frame['image_path']): img.byte().cpu().numpy(),
            }

            if 'fg_mask_path' in frame and 'fg_mask' in frame:
                fg_mask = frame['fg_mask'].cuda()
                fg_mask = fg_mask * mask

                # overwrite the original masks
                path2data.update({
                    str(frame['fg_mask_path']): fg_mask.byte().cpu().numpy(),
                })

                #  # write to new folder
                # path2data.update({
                #     str(frame['fg_mask_path']).replace('fg_masks', 'fg_masks_'): fg_mask.byte().cpu().numpy(),
                # })

            writer.submit(path2data)  # (each image and mask used to be written twice: synchronously and again here)
        writer.close()

    def get_mask(self, verts, RT, K, h, w):
        faces = self.head_model.faces.cuda()
        out_dict = self.mesh_renderer.render_rgba_vis(verts, faces, RT, K, (h, w))

        rgba_mesh = out_dict['rgba'].squeeze(0)  # (H, W, C)
        mask_mesh = rgba_mesh[..., 3]  # (H, W)
        
        # get the bottom line of the neck and disable mask for the upper part
        verts_clip = out_dict['verts_clip'][0]
        verts_ndc = verts_clip[:, :3] / verts_clip[:, -1:]
        xy = verts_ndc[:, :2]
        xy[:, 1] = -xy[:, 1]
        xy = (xy * 0.5 + 0.5) * torch.tensor([[h, w]]).cuda()
        vid_ring = self.head_model.mask.get_vid_by_region(['boundary'])
        xy_ring = xy[vid_ring]
        bottom_line = int(xy_ring[:, 1].min().item())

        mask = mask_mesh.clone()
        mask[:bottom_line] = 1

        # anti-aliasing with gaussian kernel
        k = int(0.02 * w)//2 * 2 + 1
        blur = torchvision.transforms.GaussianBlur(k, sigma=k)
        mask = blur(mask[None])[0]  #.clamp(0, 1)
        return mask

    def get_mask_tilted_line(self, verts, RT, K, h, w):
        verts_ndc = self.mesh_renderer.world_to_ndc(verts, RT, K, (h, w), flip_y=True) 

        verts_xy = verts_ndc[0, :, :2]
        verts_xy = (verts_xy * 0.5 + 0.5) * torch.tensor([w, h]).cuda()

        verts_xy_left = verts_xy[self.head_model.mask.get_vid_by_region(['neck_right_point'])]
        verts_xy_right = verts_xy[self.head_model.mask.get_vid_by_region(['neck_left_point'])]
        verts_xy_bottom = verts_xy[self.head_model.mask.get_vid_by_region(['front_middle_bottom_point_boundary'])]
        
        delta_xy = verts_xy_left - verts_xy_right
        assert (delta_xy[:, 0] != 0).all()
        k = delta_xy[:, 1] / delta_xy[:, 0]
        b = verts_xy_bottom[:, 1] - k * verts_xy_bottom[:, 0]

        x = torch.arange(w).cuda()
        y = torch.arange(h).cuda()
        yx = torch.stack(torch.meshgrid(y, x, indexing='ij'), dim=-1)

        mask = ((k * yx[:, :, 1] + b - yx[:, :, 0]) > 0).float()

        # anti-aliasing with gaussian kernel
        k = int(0.03 * w)//2 * 2 + 1
        blur = torchvision.transforms.GaussianBlur(k, sigma=k)
        mask = blur(mask[None])[0]  #.clamp(0, 1)
        return mask

def infer_gnm_params(head_model: GnmHead, gnm_params: Dict, indices:List):
    if 'static_offset' in gnm_params:
        static_offset = gnm_params['static_offset']
        if isinstance(static_offset, np.ndarray):
            static_offset = torch.tensor(static_offset)
    else:
        static_offset = None
    for k in gnm_params:
        if isinstance(gnm_params[k], np.ndarray):
            gnm_params[k] = torch.tensor(gnm_params[k])
    dev = next(head_model.buffers()).device  # the parameters follow the model (CPU or CUDA)
    gnm_params = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in gnm_params.items()}
    if static_offset is not None:
        static_offset = static_offset.to(dev)
    with torch.no_grad():
        verts = head_model(
            gnm_params['identity'][None, ...].expand(len(indices), -1),
            gnm_params['expr'][indices],
            gnm_params['rotation'][indices],
            gnm_params['head_pose'][indices],
            gnm_params['eyes_pose'][indices],
            gnm_params['translation'][indices],
            return_landmarks=False,
            static_offset=static_offset,
        )
    return verts


    
def write_json(db, tgt_folder, division=None):
    fname = "transforms.json" if division is None else f"transforms_{division}.json"
    json_path = tgt_folder / fname
    print(f"Writing database: {json_path}")
    with open(json_path, "w") as f:
        json.dump(db, f, indent=4)

def write_data(path2data):
    for path, data in path2data.items():
        path = Path(path)
        if not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)

        if path.suffix == ".jpg":
            Image.fromarray(data).save(path, quality=95)  # images (PIL's default 75 is too lossy for training)
        elif path.suffix == ".png":
            Image.fromarray(data).save(path, compress_level=1)  # masks: fast, still lossless
        elif path.suffix in [".obj"]:
            with open(path, "w") as f:
                f.write(data)
        elif path.suffix in [".txt"]:
            with open(path, "w") as f:
                f.write(data)
        elif path.suffix in [".npz"]:
            np.savez(path, **data)
        else:
            raise NotImplementedError(f"Unknown file type: {path.suffix}")

def split_json(tgt_folder: Path, train_ratio=0.7, val_camera=True):
    db = json.load(open(tgt_folder / "transforms.json", "r"))
    
    # init db for each division
    db_train = {k: v for k, v in db.items() if k not in ['frames', 'timestep_indices', 'camera_indices']}
    db_train['frames'] = []
    db_val = deepcopy(db_train)
    db_test = deepcopy(db_train)

    # divide timesteps
    nt = len(db['timestep_indices'])
    assert 0 < train_ratio <= 1
    nt_train = int(np.ceil(nt * train_ratio))
    nt_test = nt - nt_train

    # record number of timesteps
    timestep_indices = sorted(db['timestep_indices'])
    db_train['timestep_indices'] = timestep_indices[:nt_train]
    db_val['timestep_indices'] = timestep_indices[:nt_train]  # validation set share the same timesteps with training set
    db_test['timestep_indices'] = timestep_indices[nt_train:]

    if len(db['camera_indices']) > 1 and val_camera:
        # when having multiple cameras, leave one camera for validation (novel-view sythesis)
        if 8 in db['camera_indices']:
            # use camera 8 for validation (front-view of the NeRSemble dataset)
            db_train['camera_indices'] = [i for i in db['camera_indices'] if i != 8]
            db_val['camera_indices'] = [8]
            db_test['camera_indices'] = db['camera_indices']
        else:
            # use the last camera for validation
            db_train['camera_indices'] = db['camera_indices'][:-1]
            db_val['camera_indices'] = [db['camera_indices'][-1]]
            db_test['camera_indices'] = db['camera_indices']
    else:
        # one camera, or every camera kept for training: an empty validation set
        db_train['camera_indices'] = db['camera_indices']
        db_val['camera_indices'] = []
        db_test['camera_indices'] = db['camera_indices']

    # fill data by timestep index
    range_train = range(db_train['timestep_indices'][0], db_train['timestep_indices'][-1]+1) if nt_train > 0 else []
    range_test = range(db_test['timestep_indices'][0], db_test['timestep_indices'][-1]+1) if nt_test > 0 else []
    for f in db['frames']:
        if f['timestep_index'] in range_train:
            if f['camera_index'] in db_train['camera_indices']:
                db_train['frames'].append(f)
            elif f['camera_index'] in db_val['camera_indices']:
                db_val['frames'].append(f)
            else:
                raise ValueError(f"Unknown camera index: {f['camera_index']}")
        elif f['timestep_index'] in range_test:
            db_test['frames'].append(f)
            assert f['camera_index'] in db_test['camera_indices'], f"Unknown camera index: {f['camera_index']}"
        else:
            raise ValueError(f"Unknown timestep index: {f['timestep_index']}")
    
    write_json(db_train, tgt_folder, division='train')
    write_json(db_val, tgt_folder, division='val')
    write_json(db_test, tgt_folder, division='test')

def load_config(src_folder: Path):
    config_path = src_folder / "config.yml"
    if not config_path.exists():
        # the newest run folder with results (a resumed tracking leaves one folder per attempt, and the output folder
        # also holds checkpoint.pt)
        runs = sorted(p for p in src_folder.iterdir()
                      if (p / "config.yml").exists() and any(p.glob("tracked_gnm_params_*.npz")))
        assert runs, f"No tracking results in {src_folder}"
        src_folder = runs[-1]
        config_path = src_folder / "config.yml"
    assert config_path.exists(), f"File not found: {config_path}"

    cfg = yaml.load(config_path.read_text(), Loader=yaml.Loader)
    # assert isinstance(cfg, BaseTrackingConfig)
    return src_folder, cfg

def check_epoch(src_folder: Path, epoch: int):
    paths = [Path(p) for p in glob(str(src_folder / "tracked_gnm_params*.npz"))]
    epochs = [int(p.stem.split('_')[-1]) for p in paths]
    if epoch == -1:
        index = np.argmax(epochs)
    else:
        try:
            index = epochs.index(epoch)
        except ValueError:
            raise ValueError(f"Could not find epoch {epoch} in {src_folder}")

def main(
        src_folder: Path, 
        tgt_folder: Path,
        subset: Optional[str]=None,
        scale_factor: Optional[float]=None,
        background_color: Optional[str]=None,
        gnm_mode: Literal['mesh', 'param']='param',
        create_mask_from_mesh: bool=True,
        epoch: int=-1,
        train_ratio: float=0.7,
        image_format: Literal['jpg', 'png']='jpg',
        val_camera: bool=True,
    ):
    """train_ratio: leading fraction of timesteps used for training; the rest is the test split. image_format: the
    exported images (JPEG quality 95 by default: ~4x faster to write and read than PNG at 1024; masks stay PNG).
    val_camera: with several cameras, hold one out of training as the validation (novel view) split."""
    global IMAGE_SUFFIX
    IMAGE_SUFFIX = image_format
    print(f"Begin exportation from {src_folder}")
    assert src_folder.exists(), f"Folder not found: {src_folder}"
    src_folder, cfg = load_config(src_folder)

    check_epoch(src_folder, epoch)

    if epoch != -1:
        tgt_folder = Path(str(tgt_folder) + f"_epoch{epoch}")
    
    nerf_dataset_writer = NeRFDatasetWriter(cfg.data, tgt_folder, subset, scale_factor, background_color)
    nerf_dataset_writer.write()

    gnm_dataset_writer = TrackedGNMDatasetWriter(cfg.model, src_folder, tgt_folder, mode=gnm_mode, epoch=epoch)
    gnm_dataset_writer.write()

    if create_mask_from_mesh:
        mask_generator = MaskFromGNM(cfg.data, cfg.model, tgt_folder, background_color)
        mask_generator.write()

    split_json(tgt_folder, train_ratio=train_ratio, val_camera=val_camera)
    
    print("Finshed!")


if __name__ == "__main__":
    tyro.cli(main)
