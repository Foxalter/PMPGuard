from models.model_retrieval import XVLM


def main(args, config):
    model = XVLM(config=config)

if __name__=='__main__':
    main()