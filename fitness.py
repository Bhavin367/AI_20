import numpy as np
import config
import chrom_encode as ce

LEG_NAMES = config.leg_names          # L1 L2 L3 L4 R4 R3 R2 R1
N_FRAMES = ce.N_FRAMES



LOWER = ce.LOWER
UPPER = ce.UPPER


def limit_cost(genome):
   
    g = np.asarray(genome)
    return np.sum(np.clip(LOWER - g, 0, None) ** 2 + np.clip(g - UPPER, 0, None) ** 2)



HALF_CYCLE = N_FRAMES // 2
N_SWING = max(1, N_FRAMES // 4)                  # frames each leg spends in the air
GROUP_A = np.arange(config.n_legs) % 2 == 0      # True for L1, L3, R4, R2

swing_a = np.arange(N_FRAMES) < N_SWING          # group A swings in frame 0
swing_b = np.roll(swing_a, HALF_CYCLE)           # group B swings half a cycle later
SWING = np.where(GROUP_A, swing_a[:, None], swing_b[:, None])   # (frames, legs)
STANCE = ~SWING


first_a, last_a = N_SWING, N_FRAMES - 1
STANCE_START = np.where(GROUP_A, first_a, (first_a + HALF_CYCLE) % N_FRAMES)
STANCE_END = np.where(GROUP_A, last_a, (last_a + HALF_CYCLE) % N_FRAMES)



MIRROR = np.array([-1, 1, 1])


def sym_cost(genome):
   
    gait = ce.to_frames(genome)
    left = gait[:, :4]
    right_later = np.roll(gait[:, :3:-1], -HALF_CYCLE, axis=0)
    return np.sum((left * MIRROR - right_later) ** 2)



SEG_COXA, SEG_FEMUR, SEG_TIBIA = config.segment_length
BASE = np.concatenate([config.left_leg_angles, config.right_leg_angles])   # radians
MOUNT_X = config.A * np.cos(BASE)
MOUNT_Y = config.B * np.sin(BASE)


def foot_positions(genome):
    # Returns (frames, legs, 3): the x, y, z of every foot in every frame
    q = np.deg2rad(ce.to_frames(genome))
    heading = BASE + q[..., 0]
    tilt_coxa = config.coxa_elevation
    tilt_femur = tilt_coxa + q[..., 1]
    tilt_tibia = tilt_femur + q[..., 2]

    reach = (SEG_COXA * np.cos(tilt_coxa) + SEG_FEMUR * np.cos(tilt_femur)
             + SEG_TIBIA * np.cos(tilt_tibia))
    z = (SEG_COXA * np.sin(tilt_coxa) + SEG_FEMUR * np.sin(tilt_femur)
         + SEG_TIBIA * np.sin(tilt_tibia))
    x = MOUNT_X + reach * np.cos(heading)
    y = MOUNT_Y + reach * np.sin(heading)
    return np.stack([x, y, z], axis=-1)


DIST_SCALE = 100



def ground_cost(genome):
    z = foot_positions(genome)[..., 2]
    error = (z[STANCE] - config.ground_z) * DIST_SCALE
    return np.sum(error ** 2)



def lift_cost(genome):
    z = foot_positions(genome)[..., 2][SWING]
    too_low = np.clip(config.ground_z + config.lift_height - z, 0, None)
    too_high = np.clip(z - (config.ground_z + config.max_lift), 0, None)
    return np.sum(((too_low + too_high) * DIST_SCALE) ** 2)



def stride_length(genome):
    x = foot_positions(genome)[..., 0]
    legs = np.arange(config.n_legs)
    return x[STANCE_START, legs] - x[STANCE_END, legs]


def stride_cost(genome):
    too_short = np.clip(config.stride - stride_length(genome), 0, None)
    return np.sum((too_short * DIST_SCALE) ** 2)



def slip_cost(genome):
    xy = foot_positions(genome)[..., :2]
    total = 0.0
    for t in range(N_FRAMES):
        nxt = (t + 1) % N_FRAMES
        planted = STANCE[t] & STANCE[nxt]
        move = xy[nxt, planted] - xy[t, planted]          # (planted legs, 2)
        body = np.array([move[:, 0].mean(), 0.0])          # forward only
        total += np.sum(((move - body) * DIST_SCALE) ** 2)
    return total



def total_cost(genome):
    return (config.w_limit * limit_cost(genome)
            + config.w_sym * sym_cost(genome)
            + config.w_ground * ground_cost(genome)
            + config.w_lift * lift_cost(genome)
            + config.w_stride * stride_cost(genome)
            + config.w_slip * slip_cost(genome))


def fitness(genome):
    return 1.0 / (1.0 + total_cost(genome))
