"""V5.2 R8 certified progress, crossing obligations and R7 parity."""

from dataclasses import asdict, FrozenInstanceError, replace
from unittest.mock import patch

import numpy as np
import pytest

from hegel_contingency import contingency_arms as arms
from hegel_contingency.braking_profile import stop_distance
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase
from hegel_contingency.track_s import DT, TrackSPlanner
from hegel_contingency.tree_telemetry import compute_fixed_horizon_burden, reference_motion

import test_v5_controller_mechanisms as v5


# DEV-Criticality r4, b3fbc12a8 live canary. Native B0 is used only by the
# offline scorer. Both speed vectors cover the 70 prehistory + 87 scored
# decisions. The control effort measured before tick 70 is fixed at replay.
_R4_V_REF = 15.
_R4_PREHISTORY_EFFORT_S = .0009604939725250006 + 1.7004788332997124e-8
_R4_BASE_SPEED = (
    14.681053836, 14.658160158, 14.659021999, 14.640990553, 14.640718187, 14.622529960, 14.622994161,
    14.603761652, 14.605396983, 14.584990800, 14.587876915, 14.566366251, 14.570371675, 14.547813844,
    14.552843271, 14.529415921, 14.535299673, 14.511100877, 14.517728640, 14.492842610, 14.500163134,
    14.474574380, 14.482634624, 14.456472423, 14.465202994, 14.438407480, 14.447794329, 14.420385833,
    14.430445841, 14.373853556, 14.291934728, 14.118799820, 13.921766503, 13.706079462, 13.501729223,
    13.287540942, 13.083927744, 12.867401040, 12.670191974, 12.440272527, 12.323636450, 12.194937331,
    12.271297286, 12.176804432, 12.255623586, 12.160542522, 12.059162431, 12.064642028, 12.181607467,
    12.353582895, 12.567914704, 12.780677542, 12.982949896, 13.163403897, 13.317825650, 13.444495069,
    13.544395853, 13.620000092, 13.674714238, 13.712352453, 13.736584267, 13.750821457, 13.757981658,
    13.760519187, 13.760314149, 13.758732295, 13.756903345, 13.755367429, 13.754680216, 13.754752432,
    13.755935244, 13.757803387, 13.760599983, 13.763988228, 13.768178946, 13.773034586, 13.778542946,
    13.784505624, 13.790827597, 13.797370259, 13.804028963, 13.810720562, 13.817391760, 13.823985113,
    13.830492767, 13.836880470, 13.843132318, 13.849288064, 13.855348940, 13.861336775, 13.867237678,
    13.873058336, 13.878862782, 13.884588042, 13.890270985, 13.895932198, 13.901552095, 13.906997645,
    13.911998039, 13.916371400, 13.920005329, 13.922909376, 13.925131282, 13.926742810, 13.927860823,
    13.928556016, 13.928937331, 13.929069302, 13.929025792, 13.928876001, 13.928666897, 13.928440945,
    13.928201588, 13.927988475, 13.927780507, 13.927621486, 13.927489061, 13.927394994, 13.927318010,
    13.927275138, 13.927223461, 13.927213484, 13.927197128, 13.927201416, 13.927198509, 13.927206799,
    13.927217952, 13.927219962, 13.927226298, 13.927246070, 13.927282908, 13.927319247, 13.927355819,
    13.927373997, 13.927413529, 13.927426428, 13.927443941, 13.927441214, 13.927455658, 13.927458292,
    13.927466910, 13.927463708, 13.927471048, 13.927514212, 13.927596330, 13.927675503, 13.927727716,
    13.927766041, 13.927795698, 13.927818288, 13.927837313, 13.927854919, 13.927864999, 13.927868170,
    13.927888175, 13.927888129, 13.927914369,
)
_R4_A_SPEED = (
    14.681053836, 14.658160158, 14.659021999, 14.640990553, 14.640718187, 14.622529960, 14.622994161,
    14.603761652, 14.605396983, 14.584990800, 14.587876915, 14.566366251, 14.570371675, 14.547813844,
    14.552843271, 14.529415921, 14.535299673, 14.511100877, 14.517728640, 14.492842610, 14.500163134,
    14.474574380, 14.482634624, 14.456472423, 14.465202994, 14.438407480, 14.447794329, 14.420385833,
    14.430445841, 14.373853556, 14.291934728, 14.118799820, 13.921766503, 13.706079462, 13.501729223,
    13.287540942, 13.083927744, 12.867401040, 12.670191974, 12.440272527, 12.323636450, 12.194937331,
    12.271297286, 12.176804432, 12.255623586, 12.160542522, 12.059162431, 12.064642028, 12.181607467,
    12.353582895, 12.567914704, 12.780677542, 12.982949896, 13.163403897, 13.317825650, 13.444495069,
    13.544395853, 13.620000092, 13.674714238, 13.712352453, 13.736584267, 13.750821457, 13.757981658,
    13.760519187, 13.760314149, 13.758732295, 13.756903345, 13.755367429, 13.754680216, 13.732814179,
    13.629132987, 13.463222555, 13.259418606, 13.031838765, 12.790806214, 12.542212410, 12.291047916,
    12.038073263, 11.785181074, 11.534286205, 11.289623977, 11.051389855, 10.815947701, 10.584164005,
    10.357670348, 10.137732163, 9.925070414, 9.721055402, 9.528846822, 9.358098689, 9.214310063,
    9.102342405, 9.026335988, 8.988700635, 8.991405433, 9.035316743, 9.114129843, 9.216889961,
    9.327203476, 9.427844746, 9.503092601, 9.544615864, 9.549231279, 9.518956524, 9.456727395,
    9.368116836, 9.261166372, 9.140936860, 9.017714222, 8.897091149, 8.785775758, 8.688114073,
    8.610050189, 8.555109101, 8.526447742, 8.526425796, 8.555751440, 8.612886243, 8.693661662,
    8.790361766, 8.905739058, 9.081229725, 9.320166914, 9.616347943, 9.950660736, 10.294468915,
    10.644830852, 10.990536146, 11.329579823, 11.663151745, 11.992869124, 12.319457044, 12.636234327,
    12.928299805, 13.184444191, 13.399024588, 13.570771269, 13.701935390, 13.797042966, 13.861813726,
    13.902343843, 13.924477415, 13.933409221, 13.933483772, 13.928180650, 13.920157762, 13.911347633,
    13.902989710, 13.896014925, 13.890639896, 13.887325086, 13.885578069, 13.885943823, 13.887155524,
    13.890489182, 13.893515481, 13.898937147,
)

# Fixed box and lane geometry with yaw anchored to the t=86 decision.
_R4_EGO = dict(
    ego_box_offset_x_m=0.02923465706408024, ego_box_offset_y_m=0.000012652017176151276,
    ego_box_yaw_rad=0., ego_half_length_m=2.3958897590637207, ego_half_width_m=1.081725001335144,
    geometry_source="map", geometry_valid=True, lane_width_m=3.25, left_boundary_m=-1.625,
    red_light_stop_dist_m=None, right_boundary_m=1.625, speed_limit_mps=15., yaw_rad=-0.0025672870307620606,
)
# Committed dv2/y0/early at t=86, before R7_A's t=93 revision.
_R4_PREP = dict(
    start_ns=3_400_000_000, v0=13.7546802161423, a0=-.013860956266155255,
    y0=.00036522631811707106, braking_ns=3_500_000_000, override_s=1.55,
    continuation_mode="STOP", handback_s=3.5055326223216263,
)
_R4_ISSUED_BRAKE = (
    0.10740624729715276, 0.10300806278724077, 0.09258107578168769,
    0.0757248260533907, 0.052348141172069505, 0.022499405938031385,
)

# R7_A N, t=80..156. Each row gives front van range and lateral position, ego
# acceleration, lane offset, heading error, curvature, base steer and applied
# throttle, brake and steer. None marks an absent front van. Gear was 1.
_R4_N = (
    (22.3628249, -3.2516035, -4.8927118, 0.00001499, -0.00012028, 0.000019537, 0.0001135, 0., 0.10740624, 0.0001135),
    (21.7689177, -3.2479344, -4.7643362, -0.00011074, 0.00013752, 0.000019537, -0.00011636, 0., 0.10300806, -0.00011636),
    (21.1866954, -3.2519573, -4.7083956, 0.0002235, -0.0001288, -0.000019531, 0.00012084, 0., 0.09258108, 0.00012084),
    (20.6180591, -3.2468815, -4.6351988, 0.00004116, 0.00016468, -0.000019531, -0.00017017, 0., 0.07572483, -0.00017017),
    (20.0598957, -3.2533846, -4.529564, 0.00031968, -0.00014531, -0.000019531, 0.00014342, 0., 0.05234814, 0.00014342),
    (19.5152314, -3.2470104, -4.3982251, 0.00008323, 0.00018013, -0.000019531, -0.00021403, 0., 0.02249941, -0.00021403),
    (18.980493, -3.2540502, -4.2529878, 0.00030909, -0.00016448, -0.000019531, 0.00011626, 0.02730458, 0., 0.00011626),
    (18.4591745, -3.2468487, -4.0798137, 0.00021489, 0.00018386, -0.000019531, -0.00015739, 0.11123749, 0., -0.00015739),
    (17.9468552, -3.2542826, -3.8440305, 0.00088035, -0.00019591, -0.000019531, 0.00011693, 0.20480552, 0., 0.00011693),
    (17.4475569, -3.2465472, -3.4146185, 0.00054783, 0.00019398, -0.000019531, -0.00020368, 0.30348763, 0., -0.00020368),
    (16.9563579, -3.254126, -2.8756275, 0.00068497, -0.00022307, -0.000019531, 0.00016399, 0.40358958, 0., 0.00016399),
    (16.4774109, -3.2463975, -2.2392052, 0.00031873, 0.0002009, -0.000019531, -0.0002143, 0.50111145, 0., -0.0002143),
    (16.004897, -3.2545006, -1.5199885, -0.00005837, -0.00024278, -0.000019531, 0.00026202, 0.59175521, 0., 0.00026202),
    (15.5427154, -3.2458166, -0.7524468, 0.00004651, 0.0002025, 0.000019531, -0.00021735, 0.66721094, 0., -0.00017453),
    (15.0841491, -3.2542347, 0.05408, 0.0006379, -0.00023213, 0.000019531, 0.00019739, 0.7084589, 0., 0.00030541),
    (14.632843, -3.2448816, 0.8782965, 0.00025626, 0.00020676, 0.000019531, -0.0002621, 0.7108109, 0., 0.00002566),
    (14.1813682, -3.2538123, 1.5759913, -0.00011776, -0.00018898, 0.000019531, 0.00027061, 0.6753366, 0., 0.00092457),
    (13.7334043, -3.246, 2.0550176, 0.00000795, 0.00027121, 0.000019531, -0.00033936, 0.60371184, 0., 0.00095543),
    (13.2812015, -3.2539194, 2.2057853, 0.00033969, -9.7e-7, 0.000019531, 0.00001419, 0.50361419, 0., 0.0008319),
    (12.8285176, -3.2462405, 2.0129008, 0.00000292, 0.00051409, 0.000019531, -0.00040433, 0.39990032, 0., 0.00088971),
    (12.3682051, -3.2546271, 1.5047979, 0.00065313, 0.00026535, 0.000019531, -0.00022558, 0.30524814, 0., 0.00170881),
    (11.9051811, -3.2504201, 0.8303293, 0.00130979, 0.00085338, 0.000019531, -0.00081684, 0.22518408, 0., 0.00195012),
    (11.4335171, -3.2587512, 0.0923187, 0.00148051, 0.00071862, 0.000019531, -0.00069965, 0.16324125, 0., 0.00312225),
    (10.9607573, -3.25509, -0.6055681, 0.00213747, 0.00149573, -0.000019537, -0.00155423, 0.12091934, 0., 0.00357716),
    (10.4817575, -3.2649562, -1.244591, 0.00376496, 0.00157243, -0.000019537, -0.00181856, 0.0990175, 0., 0.00491115),
    (10.0048514, -3.2626444, -1.7721267, 0.0048948, 0.00261421, -0.000019537, -0.00314424, 0.09706663, 0., 0.00550967),
    (9.5249207, -3.2745541, -2.1389599, 0.00698916, 0.00296673, -0.000019537, -0.00390114, 0.11335941, 0., 0.00704291),
    (9.0504734, -3.2765804, -2.4050403, 0.0090696, 0.00432375, -0.000019537, -0.00601569, 0.14665256, 0., 0.00762955),
    (8.5758122, -3.291528, -2.464832, 0.01211193, 0.00497642, -0.000019537, -0.00759319, 0.19354501, 0., 0.00921636),
    (8.1090945, -3.2971673, -2.412597, 0.01533258, 0.00666481, -0.000019537, -0.01087056, 0.25159532, 0., 0.00963091),
    (7.6438662, -3.3155852, -2.2269308, 0.01932287, 0.00760513, -0.000019537, -0.00642592, 0.31745896, 0., 0.00172082),
    (7.1877506, -3.3248828, -1.9528305, 0.02378897, 0.00906002, -0.000019537, -0.00869978, 0.38796613, 0., 0.00054058),
    (6.7332676, -3.346175, -1.5611433, 0.02775653, 0.00912884, -0.000019537, -0.00935374, 0.45884442, 0., 0.00102566),
    (6.2877892, -3.3582158, -1.0985547, 0.03171661, 0.00990779, -0.000019537, -0.01084887, 0.5259676, 0., 0.00071435),
    (5.8452552, -3.3757317, -0.5730083, 0.03664827, 0.0096524, 6e-9, -0.01155829, 0.58468252, 0., 0.00123995),
    (5.4130008, -3.3765301, -0.0004312, 0.04060204, 0.01030047, 6e-9, -0.01325705, 0.62992209, 0., 0.00084567),
    (4.9807753, -3.3846648, 0.5864194, 0.04504629, 0.01001038, 6e-9, -0.01417802, 0.65645218, 0., 0.00133493),
    (4.5551099, -3.3828251, 1.1427776, 0.0499841, 0.01062793, 6e-9, -0.0163965, 0.65903658, 0., 0.00069396),
    (4.1260747, -3.3888414, 1.6151749, 0.05444258, 0.01034449, 6e-9, -0.01775359, 0.64168262, 0., 0.00117263),
    (3.7001982, -3.3862453, 1.9336145, 0.05891177, 0.010925, 6e-9, -0.02052728, 1, 0., -0.02052728),
    (3.2681739, -3.3922413, 2.3058552, 0.06212201, 0.00938249, 6e-9, -0.02084461, 1, 0., -0.02060661),
    (2.8363489, -3.389762, 3.5059685, 0.06369217, 0.00739003, 6e-9, -0.00808715, 1, 0., -0.01643346),
    (2.3963101, -3.3942342, 4.7762207, 0.0648, 0.00439233, 6e-9, -0.00743225, 1, 0., -0.01193285),
    (1.9601398, -3.3815484, 5.9218335, 0.06447585, 0.00224514, 6e-9, -0.00629214, 1, 0., -0.00629214),
    (1.5185327, -3.3651149, 6.6856273, 0.06419026, 0.00026215, 6e-9, -0.00518688, 1, 0., -0.00518688),
    (1.070446, -3.3434413, 6.8753087, 0.0624809, -0.00094639, 6e-9, -0.00459159, 1, 0., -0.00459159),
    (0.6049832, -3.3281556, 7.0062343, 0.06130147, -0.00209048, 0.000019531, -0.00402591, 1, 0., -0.00402591),
    (0.1227414, -3.3158359, 6.9132319, 0.05967585, -0.0029869, 0.000019531, -0.00363559, 1, 0., -0.00363559),
    (0., -3.3079382, 6.7799365, 0.05711444, -0.00382953, 0.000019531, -0.00004473, 1, 0., -0.00004473),
    (0., -3.3021199, 6.6708145, 0.05508179, -0.00433926, 0.000019531, -0.0000381, 1, 0., -0.0000381),
    (0., -3.2980882, 6.5933339, 0.05230531, -0.00458214, 0.000019531, 0.00014712, 1, 0., 0.00014712),
    (0., -3.2943397, 6.5310878, 0.04986343, -0.00468706, 0.000019531, 0.00021464, 0.91811901, 0., 0.00021464),
    (None, None, 6.3348515, 0.04697198, -0.00471636, 0.000019531, 0.00026754, 0.82358187, 0., 0.00026754),
    (None, None, 5.8406512, 0.04411675, -0.00470251, 0.000019531, 0.00100218, 0.73832899, 0., 0.00100218),
    (None, None, 5.1221657, 0.04080581, -0.0046093, -0.000019531, 0.0009896, 0.66545892, 0., 0.0009896),
    (None, None, 4.291123, 0.03801101, -0.00444738, -0.000019531, 0.00097876, 0.60607624, 0., 0.00097876),
    (None, None, 3.4344619, 0.03523893, -0.00425297, -0.000019531, 0.00095255, 0.56006926, 0., 0.00095255),
    (None, None, 2.6231043, 0.03248432, -0.00404364, -0.000019531, 0.00091803, 0.52632701, 0., 0.00091803),
    (None, None, 1.9018453, 0.02993589, -0.00383059, -0.000019531, 0.00088239, 0.50318062, 0., 0.00088239),
    (None, None, 1.2952256, 0.02720371, -0.00361967, -0.000019531, 0.00085091, 0.4887197, 0., 0.00085091),
    (None, None, 0.8107664, 0.02496567, -0.00341407, -0.000019531, 0.00093225, 0.48101422, 0., 0.00093225),
    (None, None, 0.4424965, 0.02321958, -0.00320528, -6e-9, 0.00087258, 0.47828755, 0., 0.00087258),
    (None, None, 0.1788511, 0.0204984, -0.00299702, -6e-9, 0.00086833, 0.47901192, 0., 0.00086833),
    (None, None, 0.0014055, 0.01875422, -0.00279143, -6e-9, 0.00081831, 0.48194695, 0., 0.00081831),
    (None, None, -0.1060694, 0.01700975, -0.00259116, -6e-9, 0.00077457, 0.48612082, 0., 0.00077457),
    (None, None, -0.1604112, 0.0149691, -0.00239994, -6e-9, 0.0007373, 0.49081039, 0., 0.0007373),
    (None, None, -0.1763486, 0.01322272, -0.00221672, -6e-9, 0.00070757, 0.49550498, 0., 0.00070757),
    (None, None, -0.1669824, 0.01147546, -0.00204254, -6e-9, 0.00064986, 0.49990577, 0., 0.00064986),
    (None, None, -0.139608, 0.01021531, -0.0018769, -6e-9, 0.00062035, 0.50375837, 0., 0.00062035),
    (None, None, -0.1075118, 0.00944284, -0.00172243, 0.000019537, 0.00057294, 0.50708717, 0., 0.00057294),
    (None, None, -0.0661856, 0.00769324, -0.00157543, 0.000019537, 0.00057804, 0.50971109, 0., 0.00057804),
    (None, None, -0.0350565, 0.00692019, -0.00143801, 0.000019537, 0.00053752, 0.51190972, 0., 0.00053752),
    (None, None, 0.0074237, 0.00633999, -0.00130059, 0.000019537, 0.00049846, 0.51336956, 0., 0.00049846),
    (None, None, 0.0242146, 0.00556694, -0.00117968, 0.000019537, 0.00047097, 0.5147298, 0., 0.00047097),
    (None, None, 0.0665668, 0.00479404, -0.00105345, 0.000019537, 0.00034076, 0.51524597, 0., 0.00034076),
    (None, None, 0.0606927, 0.00402157, -0.00095917, 0.000019537, 0.00033829, 0.51617783, 0., 0.00033829),
    (None, None, 0.1083838, 0.00276127, -0.00085424, -0.000019531, 0.00034095, 0.51461369, 0., 0.00034095),
)

_R4_N_BASE_THROTTLE = (1.,) * (131 - 80) + (
    0.91811904, 0.82358189, 0.73832901, 0.66545893, 0.60607626, 0.56006927, 0.52632702, 0.50318060,
    0.48871970, 0.48101422, 0.47828756, 0.47901193, 0.48194694, 0.48612081, 0.49081039, 0.49550497,
    0.49990577, 0.50375838, 0.50708715, 0.50971108, 0.51190972, 0.51336957, 0.51472983, 0.51524598,
    0.51617782, 0.51461368,
)

# Additional stationary returns by tick, sensor sector, class, gap and lateral.
_R4_N_OTHER_TRACKS = (
    (129, "side", "occluder", 0, -3.2930782),
    (130, "side", "occluder", 0, -3.2921411),
    (131, "side", "occluder", 0, -3.292322),
    (132, "side", "occluder", 0, -3.2923336),
    (133, "side", "occluder", 0, -3.2925047),
    (135, "side", "occluder", 0, -3.292359),
    (136, "side", "occluder", 0, -3.2922703),
    (137, "side", "occluder", 0, -3.2919312),
    (137, "side", "pedestrian", 0.0571262, -3.2724025),
    (138, "side", "occluder", 0, -3.2913291),
    (138, "side", "pedestrian", 0, -3.2728654),
    (139, "side", "pedestrian", 0, -3.2730554),
    (139, "front", "pedestrian", 0.7402812, -3.2716953),
    (139, "rear", "occluder", 0, -3.2904648),
    (140, "rear", "occluder", 0, -3.2898345),
    (141, "rear", "occluder", 0, -3.289399),
    (142, "rear", "occluder", 0.4811636, -3.2877027),
    (143, "side", "pedestrian", 0, -3.2734417),
    (143, "rear", "occluder", 1.1786438, -3.2867109),
    (144, "side", "pedestrian", 0, -3.2732022),
    (144, "rear", "occluder", 1.8759792, -3.2854703),
    (145, "side", "pedestrian", 0.3354763, -3.2727079),
    (145, "rear", "occluder", 2.5729095, -3.2840202),
    (146, "rear", "pedestrian", 1.0317973, -3.2719741),
    (146, "rear", "occluder", 3.2693784, -3.2823705),
    (147, "rear", "occluder", 3.9654421, -3.2805481),
    (148, "rear", "occluder", 4.6609788, -3.2790546),
    (149, "rear", "occluder", 5.3562216, -3.2779375),
    (150, "rear", "occluder", 6.0511922, -3.2757129),
    (151, "rear", "occluder", 6.7461179, -3.2743763),
    (152, "rear", "occluder", 7.4409824, -3.2728486),
    (153, "rear", "occluder", 8.1358375, -3.2713524),
    (154, "rear", "occluder", 8.8307762, -3.269613),
    (155, "rear", "occluder", 9.5257618, -3.2681732),
)

# R7_A E, t=108..147. First visible pedestrian through last visible sample,
# given as measured gap, lateral position and speed. Earlier scans saw the
# occluder alone. The replay shares the N ego prefix until this first reveal.
_R4_E = (
    (16.3570375, -2.4978593, 2.4843829), (15.8909587, -2.3709619, 2.6914135),
    (15.4283284, -2.2560238, 2.8000069), (14.9738398, -2.1284582, 2.8000069),
    (14.525929, -2.000845, 2.8000069), (14.0876416, -1.8624124, 2.8000069),
    (13.655764, -1.7422125, 2.8000069), (13.2347423, -1.6038841, 2.8000069),
    (12.8206029, -1.4794002, 2.8000069), (12.4171857, -1.3289063, 2.8000069),
    (12.0224323, -1.1838555, 2.8000069), (11.6403499, -1.0210383, 2.8000069),
    (11.2696724, -0.8720152, 2.8000069), (10.9132495, -0.7086258, 2.8000069),
    (10.5694325, -0.5609177, 2.8000069), (10.2394136, -0.4124581, 2.8000069),
    (9.9217471, -0.2891345, 2.8000069), (9.6463738, -0.1631372, 2.8000069),
    (9.4386507, -0.034154, 2.8000069), (9.2986832, 0.0988727, 2.8000069),
    (9.2259385, 0.2347274, 2.8000069), (9.2142649, 0.3745431, 2.8000069),
    (9.2094458, 0.5134193, 2.8000069), (9.1897892, 0.6519707, 2.8000069),
    (9.1579129, 0.7904031, 2.8000069), (9.1120211, 0.9331606, 2.8000069),
    (9.0495347, 1.0850381, 2.8000069), (8.97011, 1.2343626, 2.8000069),
    (8.8730404, 1.3808202, 2.8000069), (8.7573144, 1.5284318, 2.8000069),
    (8.621592, 1.6772362, 2.8000069), (8.4673269, 1.8277615, 2.8000069),
    (8.2971701, 1.9769088, 2.8000069), (8.1149847, 2.1278632, 2.8000069),
    (7.9262851, 2.2769653, 2.8000069), (7.7351272, 2.4273484, 2.8000069),
    (7.5452977, 2.5735391, 2.8000069), (7.3570512, 2.7222417, 2.8000069),
    (7.1703582, 2.8683325, 2.8000069), (6.9810282, 3.0152914, 2.8000069),
)


def _executor(*, recovery=True, obligations=True, config=v5._CONFIG, **options):
    return arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", config, monitor_version="predictive_v1", lane_verifier_version="actual_v1",
        enable_v52_shared_profile=True, enable_v52_certified_recovery=recovery,
        enable_v52_obligation_monitor=obligations, **v5._V5_FULL, **options)


def _grant(e, **kwargs):
    q = next(q for q in e.grid if q.contract_id == "dv2/y0/early")
    e.preparation = e._with_envelope(arms._Preparation(q, **kwargs), None, "nominal")
    e._owner_epoch = e.preparation.execution_envelope.owner_epoch
    e.machine.phase = ManeuverPhase.COMMITTED


def _coasting_owner(**options):
    e = _executor(**options)
    _grant(e, start_ns=56*arms._TICK_NS, v0=11.1, a0=0., y0=0., override_s=1.6)
    for _ in range(6):
        e.advance(Command(0., 0., 0., gear=1))
        e._v42_pending_accels.append(0.)
    e._v42_last_issued_accel = 0.
    return e


def _approach(tick=86, *, rear=False, gap=15.5):
    obs = v5._approach(tick, gap, 3.5, 8.99, 0., speed_limit_mps=15.)
    if rear:
        obs = replace(obs, visible_rear_tracks=(v5._track("vehicle", 30., 0., 2.),
                                                v5._track("vehicle", 40., 0., 3.)))
    return obs


def test_turn13_finite_pulses_against_independent_stop_and_inverse():
    rows = arms._pulse_bank(0., 3., .5, 6.)
    stops, _, _, _ = arms._pulse_metrics(rows, .30*8.99, 8.99, 0., 3., 6., 6., 0.)
    for extra in range(5):
        pulse = tuple(.5*i for i in (*range(1, 7), *([6]*extra), *range(5, -12, -1)))
        schedule = [(.3, 0.), *((DT, a) for a in pulse), (5., -6.)]
        motion = arms._LongitudinalMotion(8.99, schedule, command_start=.3)
        end = stops[rows.index(pulse)]
        assert end == pytest.approx(motion.x[-1], abs=1.e-12)
        buffered = 22. - .15*8.99 - .15 - end
        if extra == 0:
            assert 22. - end == pytest.approx(2.835116666666664)
            assert buffered == pytest.approx(1.336616666666664)
            assert motion.travel_at(1.25) - 8.99*1.25 == pytest.approx(.52)
        if extra == 2:
            assert buffered == pytest.approx(-.30438333333333)
    for speed in (0., 4., 6., 8.99, 15.):
        for gain in (3.65, 6.):
            d = stop_distance(speed, gain, 6., 6.) + .3*speed
            assert arms._stop_speed_ceiling(d, gain, 6., 6., .3) == pytest.approx(speed)


@pytest.mark.parametrize("obligations", [False, True])
def test_capped_backup_no_drift_snapshot_and_command_identity(obligations):
    e = _coasting_owner(obligations=obligations)
    initial = e.preparation
    first = e.evaluate(_approach(), v5._BASE)
    cert = e._recovery_certificate
    assert e._r8["recovery_applied"] and e._r8["obligation_state"] == "CAPPED_RECOVERY"
    assert first.u_selected == cert.command_prefix[0] and first.u_selected.throttle == pytest.approx(1./6.)
    assert e._r8["margin_held_m"] < 0. < cert.front_margin_m
    assert e._r8["margin_pulse_stop_m"] >= cert.front_margin_m
    assert e.monitor_record["front_margin_m"] == cert.front_margin_m
    assert not e.monitor_record["override_applied"] and cert.progress_gain_m > 0.
    assert cert.backup_commands[-1].brake == 1.
    with pytest.raises(FrozenInstanceError):
        cert.owner_epoch = 9
    e.advance(replace(first.u_selected, gear=1))
    checkpoint = e.snapshot_state()
    clone = _executor(obligations=obligations)
    clone.restore_state(checkpoint)
    assert clone._recovery_certificate == cert
    with pytest.raises(ValueError, match="incompatible"):
        _executor(obligations=not obligations).restore_state(checkpoint)
    with pytest.raises(ValueError, match="incompatible"):
        clone.restore_state(dict(checkpoint, enable_v52_certified_recovery=False))
    with patch.object(arms, "_pulse_bank", return_value=()):
        obs = _approach(87, gap=15.5-8.99*DT)
        other = clone.evaluate(obs, v5._BASE)
        result = e.evaluate(obs, v5._BASE)
    assert result == other and clone.decision_state_digest == e.decision_state_digest
    assert e._recovery_certificate.guard_deadline_ns == cert.guard_deadline_ns
    assert e._owner_epoch == cert.owner_epoch and e.preparation == initial
    assert result.u_selected == cert.backup_commands[0]
    assert e.machine.phase == ManeuverPhase.COMMITTED
    assert tuple(e._v42_pending_accels)[-2:] == (.5, 1.)


def test_certified_exemption_is_bound_to_fifo_observation_and_pedal():
    e = _coasting_owner()
    obs = _approach()
    e._update_arrival_locus(obs)
    scene = e._protection_scene(obs, v5._scene(obs))
    cert = e._certify_recovery(obs, scene, e.preparation, v5._BASE)
    e._recovery_certificate = cert
    command = cert.command_prefix[0]

    def select(candidate, observation=obs):
        return e._shared_predictive_monitor(observation, v5._BASE, candidate, scene,
                                            e.preparation, include_hidden=True)

    assert select(command)[1]["selected_mode"] == "CAPPED_RECOVERY"
    assert select(v5._BASE)[0].throttle == 0.
    assert select(command, _approach(87))[1]["selected_mode"] != "CAPPED_RECOVERY"
    e._v42_pending_accels.append(3.)
    assert select(command)[1]["selected_mode"] != "CAPPED_RECOVERY"


@pytest.mark.parametrize("sensor", ["front", "speed", "rear", "lidar"])
def test_recovery_never_admitted_on_missing_packet(sensor):
    e = _coasting_owner()
    obs = _approach()
    e.evaluate(replace(obs, packets=tuple(p for p in obs.packets if p.sensor != sensor)), v5._BASE)
    assert not e._r8["recovery_applied"] and e._r8["recovery_rejection_reason"] == "stale"


def test_dual_rear_settlement_can_veto_same_pulse():
    for buffer, applied in ((2., False), (1., True)):
        e = _coasting_owner(config=replace(v5._CONFIG, rear_buffer_m=buffer))
        e.evaluate(_approach(rear=True), v5._BASE)
        assert e._r8["recovery_applied"] is applied
        assert e._r8["binding_fifo_uid"] and (e._r8["margin_rear_strong_brake_m"] >= 0.) is applied
        if not applied:
            assert e._r8["recovery_rejection_reason"] == "rear"
            assert e._recovery_certificate is None


def test_uncommitted_observations_do_not_authorize_virtual_emergency():
    e = _executor()
    before = e.evaluate(_approach(gap=2.), v5._BASE)
    assert e._r8["obligation_state"] == "BASE_UNCOMMITTED"
    assert not e._r8["unresolved_conflict"] and before.u_selected == v5._BASE
    assert len(e._hidden_sweeps()) == 3
    after = e.evaluate(v5._approach(87, 2., 0., 9., 0.), v5._BASE)
    assert after.u_selected.brake == 1.


def test_uncleared_duty_survives_exit_and_mitigates_until_rear_passes():
    e = _coasting_owner(recovery=False)
    obs = _approach()
    e._update_arrival_locus(obs)
    uid = e._arrival_state.loci[0].locus_uid
    duty = e._obligations[uid]
    assert duty.active and duty.state == "OWNED"
    e.preparation = None
    e.machine.phase = ManeuverPhase.BASE
    e.evaluate(_approach(87, gap=15.05), v5._BASE)
    assert e._r8["obligation_state"] == "BASE_WITH_OBLIGATION"
    assert e._r8["obligation_created_ns"] == duty.created_ns
    conflicts = 0
    for t in range(88, 157):
        r = e.evaluate(v5._observation(tick=t, speed_mps=9.), v5._BASE)
        if e._r8["unresolved_conflict"]:
            conflicts += 1
            assert e._r8["obligation_state"] == "UNRESOLVED"
            assert e._r8["retirement_reason"] is None and r.u_selected.brake == 0.
            assert e.physically_feasible is False
        if e._r8["obligation_state"] == "CLEARED":
            assert e._r8["retirement_reason"] == "physical_clearance"
            assert e._r8["obligation_retired_ns"] == t*arms._TICK_NS
            break
    else:
        pytest.fail("missing physical retirement")
    assert conflicts > 1 and not e._obligations[uid].active


def test_unresolved_is_local_and_cannot_disable_visible_or_other_crossing_checks():
    e = _coasting_owner(recovery=False)
    obs = v5._observation(v5._track("occluder", 2., 3.5), v5._track("occluder", 24., -3.5),
                          tick=86, speed_mps=10.)
    e._update_arrival_locus(obs)
    e.preparation = None
    e.machine.phase = ManeuverPhase.BASE
    result = e.evaluate(v5._observation(tick=87, speed_mps=10.), v5._BASE)
    a, b = e._obligations.values()
    assert a.state == "UNRESOLVED" and b.state == "BASE_WITH_OBLIGATION"
    assert result.u_selected.throttle == 0.
    r = e.evaluate(v5._observation(v5._track("pedestrian", .1, .1), tick=88, speed_mps=9.), v5._BASE)
    assert r.u_selected.brake == 1. and e._r8["unresolved_conflict"]


# These offer+feedback digests were measured on the untouched b3fbc12a8
# sources. They include controller memory, commands, settings and telemetry.
@pytest.mark.parametrize("flags,digest", [
    ((), "5ba1b057799d824b2355afa8fd2952fa932170ec850c5a41a99e0914cb79609a"),
    (("shared_profile",), "9d05dfcdfd5d7003e752b32a31907f56957fa841474e4e7ee45291b8fcda9dc5"),
    (("shared_profile", "arrival_window"), "372b40d6abb8dc7b93ad8a3f66a2e9501928e0daf144c21dbf0285a91ca8f330"),
    (("shared_profile", "arrival_window", "early_handback"),
     "bd287fdaaeac1a5219cb64d215240a1aebf10f54c334a97d3f0ba848f8df7789"),
])
def test_disabled_r8_matches_pinned_r7_worker(tmp_path, flags, digest):
    config = v5._tree_config(tmp_path, **asdict(v5._CONFIG), **v5._V5_FULL,
                             **{"enable_v52_"+key: True for key in flags})
    _, rows = v5._legacy_replay(dict(config, **dict.fromkeys(arms._R8_SWITCHES, False)))
    assert all("r8" not in r for r in rows)
    assert arms.canonical_digest(rows) == digest


def _r4_packet(t, displacement=0., delta_v=0., delta_a=0.):
    gap, y, a, offset, heading, curvature, steer, th, br, applied_steer = _R4_N[t-80]
    tracks = {"side": [], "rear": [], "front": []}
    if gap is not None:
        tracks["front"].append(v5._track("occluder", max(0., gap-displacement), y))
    for tick, sector, kind, d, lateral in _R4_N_OTHER_TRACKS:
        if tick == t:
            tracks[sector].append(v5._track(kind, max(0., d-displacement), lateral))
    obs = v5._observation(*tracks["front"], tick=t, speed_mps=_R4_A_SPEED[t]+delta_v, accel_mps2=a+delta_a,
                          lateral_offset_m=offset, relative_heading_rad=heading, curvature_inv_m=curvature, **_R4_EGO)
    obs = replace(obs, visible_side_tracks=tuple(tracks["side"]), visible_rear_tracks=tuple(tracks["rear"]))
    return obs, Command(_R4_N_BASE_THROTTLE[t-80], steer, 0.), Command(th, applied_steer, br, gear=1)


def _r4_owner():
    e = _executor(enable_v52_arrival_window=True)
    _grant(e, **_R4_PREP)
    for t in range(80, 86):
        obs, _, c = _r4_packet(t)
        e._update_arrival_locus(obs)
        e.advance(c)
        e._v42_last_issued_accel = -6.*_R4_ISSUED_BRAKE[t-80]
        e._v42_pending_accels.append(e._v42_last_issued_accel)
        e.previous = obs
    return e


def _r4_replay(end=156):
    """DEV-only longitudinal perturbation around the measured response.

    Apply command differences to the recorded speed increments after six
    actuator slots. Translate delayed range by the corresponding past
    position difference. Lane observations and base plans are replayed.
    This is a conditional offline estimate, not a new PhysX rollout.
    """
    e = _r4_owner()
    dx, dv, da = [0.]*87, 0., 0.
    commands, deltas, diagnostics = [], [0.]*86, []
    speeds = list(_R4_A_SPEED)
    for t in range(86, end+1):
        obs, base, recorded = _r4_packet(t, dx[t-3], dv, da)
        result = e.evaluate(obs, base)
        issued = replace(result.u_selected, gear=1)
        commands.append(issued)
        diagnostics.append(e.telemetry()["r8"])
        e.advance(issued)
        deltas.append(arms._command_accel(issued, e.config) - arms._command_accel(recorded, e.config))
        if t+1 < len(speeds):
            da = deltas[t-6]
            dv_next = min(15.-speeds[t+1], max(-speeds[t+1], dv+DT*da))
            dx.append(dx[-1] + .5*DT*(dv+dv_next))
            dv = dv_next
            speeds[t+1] += dv
    return e, speeds, commands, diagnostics, dx


def _burden(speeds):
    def motion(series):
        return reference_motion(dict(prehistory_s=3.5, decisions=[
            dict(observation=dict(ego=dict(speed_mps=v, accel_mps2=(v-series[max(i-1, 0)])/DT)))
            for i, v in enumerate(series)]))
    fixed = compute_fixed_horizon_burden(motion(_R4_BASE_SPEED), motion(speeds), horizon_ticks=87)
    assert fixed["horizon_ticks"] == len(speeds) == 157
    return (fixed["speed_deficit_m"]/_R4_V_REF + _R4_PREHISTORY_EFFORT_S)/fixed["horizon_seconds"]


def test_recorded_r4_n_progress_and_matched_emergency_reveal():
    _, speeds, nominal, info, dx = _r4_replay()
    active = [t for t, d in enumerate(info, 86) if d["recovery_applied"]]
    assert active[0] == 86 and len(active) > 1 and dx[119] > 0.
    assert all(info[t-86]["margin_certified_suffix_m"] > arms._ROUND_OFF_M for t in active)
    assert len({info[t-86]["guard_deadline_ns"] for t in active}) == 1
    assert _burden(_R4_A_SPEED) == pytest.approx(.10167029518914898, abs=1.e-11)
    assert _burden(speeds) < _burden(_R4_A_SPEED)
    # Never attribute a successful clearance to loss of stop reserve.
    assert all(d["obligation_state"] != "CLEARED" for d in info if d["unresolved_conflict"])
    # Emergency and nominal packets are identical through t=107. At
    # t=108 the first different scan includes a moving pedestrian.
    e, emergency, prefix, _, distances = _r4_replay(107)
    assert prefix == nominal[:22] and emergency[:109] == speeds[:109]
    speed = emergency[108]
    # Remove the last three ticks of approach travel from the first
    # measured gap. After reveal propagate both range and the actual FIFO.
    gap = _R4_E[0][0] - distances[105] - DT*sum(emergency[105:108])
    fifo = e._v42_pending_accels.copy()
    prior = [gap + DT*sum(emergency[i:108]) for i in range(105, 108)]
    planner = TrackSPlanner(e.config)
    a = (speed - emergency[107])/DT
    for t, (_, y, pedestrian_speed) in enumerate(_R4_E, 108):
        prior.append(gap)
        measured = prior[-4]
        front = [v5._track("pedestrian", measured, y, pedestrian_speed)]
        van = measured - (_R4_E[0][0] - _R4_N[108-80][0])
        if van >= -4.:
            front.append(v5._track("occluder", max(0., van), -3.3))
        obs = v5._observation(*front, tick=t, speed_mps=speed, accel_mps2=a, **_R4_EGO)
        result = e.evaluate(obs, planner.propose(obs))
        issued = replace(result.u_selected, gear=1)
        if t == 108:
            assert issued.brake == 1.
        assert not e._r8["recovery_applied"]
        planner.apply_feedback(issued)
        e.advance(issued)
        a = fifo.popleft()
        fifo.append(arms._command_accel(issued, e.config))
        following = max(0., speed+DT*a)
        gap -= .5*DT*(speed+following)
        assert gap > .15
        speed = following
    assert gap > stop_distance(speed, 6., 6.) + .3*speed + .15


def test_pending_revision_ghost_and_lane_are_independent_vetoes():
    for veto in ("visible_or_memory", "geometry", "lane", "side"):
        e = _coasting_owner()
        obs = _approach()
        if veto == "visible_or_memory":
            e._update_track_memory(v5._observation(v5._track("pedestrian", 10., 0.), tick=85), DT)
        elif veto == "geometry":
            obs = replace(obs, ego=dict(obs.ego, geometry_valid=False))
        elif veto == "lane":
            obs = replace(obs, ego=dict(obs.ego, relative_heading_rad=.1))
        else:
            obs = replace(obs, visible_side_tracks=(v5._track("vehicle", .05, 1.),),
                          ego=dict(obs.ego, lateral_offset_m=-.02))
        e.evaluate(obs, v5._BASE)
        assert e._r8["recovery_rejection_reason"] == veto and not e._r8["recovery_selected"]

    e = _coasting_owner()
    obs = _approach()
    e._update_arrival_locus(obs)
    revision = arms.RevisionOverlay(obs.decision_ns+arms._TICK_NS, 1., 1., 0., "dv3/y0/early", "")
    pending = replace(e.preparation, revision=revision)
    assert e._certify_recovery(obs, v5._scene(obs), pending, v5._BASE) is None
    assert e._r8["recovery_rejection_reason"] == "protected_or_pending"


def test_recovery_base_ceiling_and_discrete_slew_through_committed_stop():
    for throttle in (.1, .4, 1.):
        e = _coasting_owner()
        e.evaluate(_approach(), replace(v5._BASE, throttle=throttle))
        cert = e._recovery_certificate
        commands = cert.command_prefix + cert.backup_commands
        assert all(c.throttle <= throttle and not c.throttle*c.brake for c in commands)
        accels = [0.] + [arms._command_accel(c, e.config) for c in commands]
        assert max(abs(np.diff(accels))) <= .5 + 1.e-12 and accels[-1] == -6.
    e = _coasting_owner()
    obs = _approach()
    e.evaluate(replace(obs, ego=dict(obs.ego, speed_limit_mps=8.99)), v5._BASE)
    assert not e._r8["recovery_applied"]


def test_transfer_requires_preview_and_actual_arbitration_then_keeps_solids():
    for override in (True, False):
        e = _coasting_owner(enable_v52_early_handback=True)
        monitor = e._shared_predictive_monitor

        def arbitrate(*args, **kwargs):
            selected, record = monitor(*args, **kwargs)
            if override:
                return replace(selected, throttle=0., brake=1.), dict(record, override_applied=True)
            return selected, record

        with patch.object(e, "_shared_predictive_monitor", side_effect=arbitrate):
            e.evaluate(_approach(gap=40.), v5._BASE)
        assert e.machine.phase == ManeuverPhase.RECOVERING
        assert e._arrival_state.solids and len(e._hidden_sweeps()) == 3
        if override:
            assert e._r8["obligation_state"] == "BASE_WITH_OBLIGATION"
            assert e._r8["retirement_reason"] is None
        else:
            assert e._r8["obligation_state"] == "CLEARED"
            assert e._r8["retirement_reason"] == "verified_transfer"


def test_due_guard_cannot_be_postponed_by_phase_exit():
    e = _coasting_owner(recovery=False)
    obs = _approach()
    e._update_arrival_locus(obs)
    uid, = e._obligations
    deadline = obs.decision_ns + arms._TICK_NS
    e._obligations[uid] = replace(e._obligations[uid], guard_deadline_ns=deadline)
    e.preparation = None
    e.machine.phase = ManeuverPhase.BASE
    r = e.evaluate(_approach(87, gap=15.05), v5._BASE)
    assert r.u_selected.brake == 1. and e._r8["guard_deadline_ns"] == deadline
    assert e._r8["obligation_state"] == "BASE_WITH_OBLIGATION"


def test_obligation_grant_and_revision_keep_identity_and_creation_clock():
    e = _coasting_owner(recovery=False)
    obs = _approach()
    prep = replace(e.preparation, start_ns=obs.decision_ns)
    e.preparation = prep
    e._update_arrival_locus(obs)
    uid, = e._obligations
    initial = e._obligations[uid]
    assert initial.state == "INITIATION" and initial.created_ns == obs.decision_ns
    e.revision_applied = True
    e._update_arrival_locus(_approach(87, gap=15.05))
    assert e._obligations[uid] == replace(initial, state="REVISION")
    e.revision_applied = False
    e._update_arrival_locus(_approach(88, gap=14.6))
    assert e._obligations[uid] == replace(initial, state="OWNED")


def test_verified_r4_prefix_improves_progress_with_identical_recorded_suffix():
    # Isolate the certified commands' contribution. Give no additional
    # progress credit to later mitigation. This is an offline ablation.
    _, _, commands, info, _ = _r4_replay(98)
    assert info[-2]["recovery_applied"] and not info[-1]["recovery_applied"]
    speeds = list(_R4_A_SPEED)
    dv = 0.
    for t in range(86, len(speeds)-7):
        if t < 98:
            _, _, reference = _r4_packet(t)
            dv += DT * (arms._command_accel(commands[t-86], v5._CONFIG)
                        - arms._command_accel(reference, v5._CONFIG))
        speeds[t+7] += dv
    assert _burden(speeds) < _burden(_R4_A_SPEED)


def benchmark_r8(*, rear_buffer_m=2., followers=True, already_active=False):
    """Time 100 warmed decision ticks with a reproducible delayed approach.

    Rewind outside each timed interval to compare identical causal inputs.
    Range at t is the stationary object's range at t-6, so the true gap
    at t=86 is 15.5 - 0.30*8.99. Run separately from concurrent tests.
    """
    from time import perf_counter_ns
    from hegel_contingency._native_kernel import get_native_backend_seal

    seal = get_native_backend_seal()
    assert seal["backend_id"] == "c99_lattice_v1" and seal["fallback_policy"] == "strict_fail_closed"
    e = _coasting_owner(config=replace(v5._CONFIG, rear_buffer_m=rear_buffer_m), library_version="v3")
    for t in range(80, 86):
        sample = _approach(t, rear=followers, gap=15.5+(86-t)*8.99*DT)
        e._update_arrival_locus(sample)
        e.previous = sample
    # During these first five issues the six delayed feedback slots are
    # still coast. Each nonzero issue changes the next pending FIFO.
    samples = []
    coast = Command(0., 0., 0., gear=1)
    for t in range(86, 91 if already_active else 87):
        obs = _approach(t, rear=followers, gap=15.5-(t-86)*8.99*DT)
        rears = tuple(dict(r, gap_m=r["gap_m"]+(8.99-r["speed_mps"])*(t-86)*DT)
                      for r in obs.visible_rear_tracks)
        obs = replace(obs, visible_rear_tracks=rears)
        if not already_active or e._recovery_certificate is not None:
            samples.append((e.snapshot_state(), obs))
        e.evaluate(obs, v5._BASE)
        e.advance(coast)
        if already_active:
            assert e._r8["recovery_applied"]
    times = []
    for i in range(116):
        checkpoint, obs = samples[i % len(samples)]
        e.restore_state(checkpoint)
        start = perf_counter_ns()
        e.evaluate(obs, v5._BASE)
        e.advance(coast)
        elapsed_ms = (perf_counter_ns() - start)/1.e6
        if i >= 16:
            times.append(elapsed_ms)
        if already_active:
            assert e._r8["recovery_applied"]
        assert len(e._hidden_sweeps()) == 3
        assert e._r8["front_measurement_age_bound_s"] == .30
        assert e._r8["candidate_count"] > e._r8["feasible_candidate_count"]
    return np.percentile(times, (50, 95, 99, 100)), e._r8
