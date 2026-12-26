# source this after "conda activate rose_p35": sets the MuJoCo path and CPU settings
export MUJOCO_PY_MJPRO_PATH=$HOME/.mujoco/mjpro131 LD_LIBRARY_PATH=$HOME/.mujoco/mjpro131/bin
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=
REPRO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# run_all.sh sets WORKER, so that parallel runs do not compile in the same folder
export THEANO_FLAGS="device=cpu,floatX=float64,gcc.cxxflags=-O3 -march=native,base_compiledir=$REPRO/.theano${WORKER:+/worker_$WORKER}"
if ! python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 5))' 2>/dev/null; then
  echo "The Python 3.5 environment is not active. Run: conda activate rose_p35, then: source env.sh" >&2
  return 1
fi
