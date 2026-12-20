from guard72 import *
def startup():
    state('2','CPU 阶段核验决策封条和依赖')
    import scoring
    scoring.run()
if __name__=='__main__':protect('2',startup)
