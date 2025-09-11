import os
import jax._src.xla_bridge as xb

def initialize():
  path = os.path.join(os.path.dirname(__file__), 'pjrt_c_api_cpu_plugin.so')
  print("Initialize pjrt plugin", flush=True)
  xb.register_plugin('cpu_client', priority=500, library_path=path, options=None)
  print("Initialized pjrt plugin", flush=True)
