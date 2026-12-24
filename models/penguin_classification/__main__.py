from sys import argv

from . import train, test

match argv[-1]:
    case "--train":
        train.main()
    case "--test":
        test.main()

