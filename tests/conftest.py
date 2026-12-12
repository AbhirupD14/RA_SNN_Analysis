import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)
# Inside the SNN monorepo the original engine lives one level up; a standalone
# checkout can point at one with SNN_ENGINE_REPO. The engine differential test uses the
# engine when it is importable and skips otherwise, so the rest of the suite is
# standalone.
for _cand in (os.environ.get('SNN_ENGINE_REPO'), os.path.dirname(PROJECT)):
    if _cand and os.path.isdir(os.path.join(os.path.abspath(os.path.expanduser(_cand)),
                                            'backend')):
        sys.path.insert(1, os.path.abspath(os.path.expanduser(_cand)))
        break
