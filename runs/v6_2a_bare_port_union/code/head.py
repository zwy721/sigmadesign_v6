from load_frozen import init
import assembly
import decorate
# Reuse the sealed head, gate and paired evaluation code verbatim.
assembly.build_inputs=lambda:init('union')
decorate.main()
