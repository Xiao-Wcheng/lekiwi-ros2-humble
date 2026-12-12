"""ACT consumes six joints; keyboard remains the only base input at deployment."""
import importlib.util
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import pytest

RUNTIME=Path(__file__).parents[3]/'runtime'

def load(name):
    path=RUNTIME/(name+'.py')
    assert path.is_file(), f'Missing arm-only deployment helper: {path.name}'
    spec=importlib.util.spec_from_file_location('tested_'+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def model(state=6,action=6):
    return SimpleNamespace(input_features={'observation.state':SimpleNamespace(shape=(state,))},
                           output_features={'action':SimpleNamespace(shape=(action,))})


def test_six_joint_checkpoint_is_accepted_and_mobile_nine_joint_model_is_rejected():
    validation=load('policy_validation')
    validation.validate_policy_state_action(model())
    for state,action in [(9,6),(6,9),(9,9)]:
        with pytest.raises(ValueError,match='(six|6)'):
            validation.validate_policy_state_action(model(state,action))


@pytest.mark.parametrize('run_fails',[False,True])
def test_keyboard_base_is_removed_before_teardown_even_when_policy_run_fails(run_fails):
    module=load('arm_policy')
    calls=[];provider=[None];shutdown=Event()
    class Robot:
        teleop_keys={'quit':'q'}
        def set_base_action_provider(self,fn,*,stop_requested=None):
            provider[0]=fn;calls.append('provider-on' if fn else 'provider-off')
        def _from_keyboard_to_base_action(self,pressed):
            return {'x.vel':.1 if 'w' in pressed else 0.,'y.vel':0.,'theta.vel':0.}
    class Keyboard:
        is_connected=False
        def connect(self):self.is_connected=True;calls.append('keyboard-connect')
        def get_action(self):return {'w':None}
        def disconnect(self):self.is_connected=False;calls.append('keyboard-close')
    class Strategy:
        def setup(self,context):calls.append('setup')
        def run(self,context):
            calls.append('run')
            assert provider[0]() == {'x.vel':.1,'y.vel':0.,'theta.vel':0.}
            if run_fails:raise RuntimeError('inference fault')
        def teardown(self,context):
            assert provider[0] is None, 'Homing must use base zero instead of held keyboard input'
            calls.append('teardown')
    context=SimpleNamespace(hardware=SimpleNamespace(robot_wrapper=SimpleNamespace(inner=Robot())))
    call=lambda:module.run_policy_with_keyboard(context,Strategy(),shutdown,keyboard_factory=Keyboard)
    if run_fails:
        with pytest.raises(RuntimeError,match='inference fault'):call()
    else:call()
    assert calls==['keyboard-connect','provider-on','setup','run','provider-off','keyboard-close','teardown']


def test_keyboard_construction_failure_still_releases_connected_rollout():
    module=load('arm_policy');calls=[]
    robot=SimpleNamespace(set_base_action_provider=lambda fn:calls.append('off'))
    context=SimpleNamespace(hardware=SimpleNamespace(robot_wrapper=SimpleNamespace(inner=robot)))
    strategy=SimpleNamespace(teardown=lambda context:calls.append('teardown'))
    def fail():raise RuntimeError('no keyboard')
    with pytest.raises(RuntimeError,match='no keyboard'):
        module.run_policy_with_keyboard(context,strategy,SimpleNamespace(),keyboard_factory=fail)
    assert calls==['off','teardown']


def test_actual_six_joint_client_and_keyboard_send_nine_wire_fields_with_no_learned_base():
    import json
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
    from lerobot.rollout.robot_wrapper import ThreadSafeRobot
    from lerobot.utils.errors import ActionDispatchCancelled
    client=LeKiwiClient(LeKiwiClientConfig(remote_ip="unused", cameras={}, arm_only=True))
    client._is_connected=True
    packets=[];pressed=[{"w":None}]
    class Socket:
        def send_string(self,text,**kwargs):packets.append(json.loads(text)["action"])
    client.zmq_cmd_socket=Socket()
    class Keyboard:
        is_connected=False
        def connect(self):self.is_connected=True
        def get_action(self):return pressed[0]
        def disconnect(self):self.is_connected=False
    goals=dict.fromkeys(client.action_features,20.)
    goals["arm_gripper.pos"]=50.
    shutdown=Event()
    class Strategy:
        def setup(self,ctx):pass
        def run(self,ctx):
            assert len(client.action_features)==6
            client.send_action(goals)
            assert packets[-1]["x.vel"]==.1
            pressed[0]={"w":None,"+":None}
            client.send_action(goals);client.send_action(goals)
            assert packets[-1]["x.vel"]==.2
            pressed[0]={}
            client.send_action(goals)
            assert packets[-1]["x.vel"]==0.
            pressed[0]={"q":None, "w":None}
            count = len(packets)
            with pytest.raises(ActionDispatchCancelled):
                client.send_action(goals)
            assert shutdown.is_set()
            assert len(packets) == count
            assert client._base_action_provider() == {"x.vel": 0., "y.vel": 0., "theta.vel": 0.}
            pressed[0]={"w":None}
        def teardown(self,ctx):
            client.send_action(goals)
            assert packets[-1]["x.vel"]==0., "Homing must ignore held movement keys"
    context=SimpleNamespace(hardware=SimpleNamespace(robot_wrapper=ThreadSafeRobot(client)))
    load("arm_policy").run_policy_with_keyboard(context,Strategy(),shutdown,keyboard_factory=Keyboard)
    assert packets[-2] == {"x.vel": 0., "y.vel": 0., "theta.vel": 0.}
    policy_and_home_packets = packets[:-2] + packets[-1:]
    assert all(set(packet)==set(goals)|{"x.vel","y.vel","theta.vel"} for packet in policy_and_home_packets)
    assert all({key:packet[key] for key in goals}==goals for packet in policy_and_home_packets)
    client._is_connected=False
