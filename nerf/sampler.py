import math
from typing import List

import torch
from ray_utils import RayBundle
from pytorch3d.renderer.cameras import CamerasBase



# Sampler which implements stratified (uniform) point sampling along rays
class StratifiedRaysampler(torch.nn.Module):
    def __init__(
        self,
        cfg
    ):
        super().__init__()

        self.n_pts_per_ray = cfg.n_pts_per_ray
        self.min_depth = cfg.min_depth
        self.max_depth = cfg.max_depth

    def forward(
        self,
        ray_bundle,
    ):
        # extract origins and direction from ray_bundle
        origins = ray_bundle.origins # (N, 3)
        directions = ray_bundle.directions # (N, 3)
        N = directions.shape[0]
        device = directions.device
        print('N', N)
        # TODO (Q1.4): Compute z values for self.n_pts_per_ray points uniformly sampled between [near, far]
        z_vals = torch.linspace(self.min_depth, self.max_depth, self.n_pts_per_ray) # (n_pts_per_ray, )
        z_vals = z_vals.to(device)

        print('n_pts_per_ray', self.n_pts_per_ray)
        z_vals_broadcast = z_vals.unsqueeze(0).expand(N, self.n_pts_per_ray) 


        directions_broadcast = directions.unsqueeze(1).expand(N, self.n_pts_per_ray, 3)
        origins_broadcast = origins.unsqueeze(1).expand(N, self.n_pts_per_ray, 3)

        origins_z_broadcast = origins_broadcast[..., 2]

        print('z vals bc shape', z_vals_broadcast.shape)
        print('origins_z_bc shape', origins_z_broadcast.shape)

        k = z_vals_broadcast - origins_z_broadcast # (N, n)
        k_broadcast = k.unsqueeze(2).expand(N, self.n_pts_per_ray, 3)


        #print('directions_broadcast shape', directions_broadcast.shape)

        #print('k shape', k_broadcast.shape)
        sample_points = k_broadcast * directions_broadcast + origins_broadcast
        # TODO (Q1.4): Sample points from z values
        sample_points = torch.zeros([N, self.n_pts_per_ray, 3])
        #print('origins', origins)
        # lets do the long way first, without vectorization, 
        # for i in range(N):
        #     cur_ray = directions[i] # (3,)
        #     cur_origin = origins[i] # (3,)
        #     for t in range(self.n_pts_per_ray):
        #         z_val = z_vals[t]
        #         k = (z_val - origins[2]) / cur_ray[2]
        #         cur_pts = k * cur_ray + cur_origin 
        #         sample_points[i, t] = cur_pts 
        
        # Return
        return ray_bundle._replace(
            sample_points=sample_points,
            sample_lengths=z_vals * torch.ones_like(sample_points[..., :1], device=device),
        )


sampler_dict = {
    'stratified': StratifiedRaysampler
}