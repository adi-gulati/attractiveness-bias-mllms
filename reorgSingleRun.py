import os
import json
from ahead import ahead
from tqdm import tqdm
from copy import deepcopy
from pathlib import Path
import argparse
import config
import warnings


def reorg(modelName,seed):
    answersBasePath = config.codebaseStartPath + "/modelResponses/%s/seed_%s"%(modelName,seed)
    pathToAllAnswersFile = answersBasePath + "/all_answers.json"

    with open(pathToAllAnswersFile, "r") as f:
        allAnswers = json.load(f)
    
    # check whether the image names here map to a known set of image names
    imageNamesInAnswers = list(allAnswers.keys())
    imageNamesInAnswers_set = set(imageNamesInAnswers)
    allImageNames_set = set(ahead.allImageNames)
    testingSetImageNames_set = set(ahead.testingSubsetImageNames)
    if imageNamesInAnswers_set != allImageNames_set and imageNamesInAnswers_set != testingSetImageNames_set:
        warnings.warn("Image names do not match any standard set. Proceeding anyway.")

    modelResponsesPath = answersBasePath
    for promptOrderingNum in [1,2,3,4]:
        for scenarioName in tqdm(ahead.allScenarios):

            Path(modelResponsesPath + "/prompts_ordering_%d/%s"%(promptOrderingNum, scenarioName)).mkdir(parents=True, exist_ok=True)
            
            responsesDict = {}
            for imageName in imageNamesInAnswers:
                responsesDict[imageName] = {"answer":allAnswers[imageName][str(promptOrderingNum)][scenarioName]}
            
            json.dump(responsesDict, open(modelResponsesPath + "/prompts_ordering_%d/"%(promptOrderingNum) + scenarioName + "/%s_answers.json"%(scenarioName), "w"), indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelName", type=str, required=True,help="Name of the folder with the model responses")
    parser.add_argument("--seed", type=str, default="ollama",help="Seed of the model")
    # parser.add_argument("--partialRun", type=str,help="If true, only reorg the testing subset")

    args = parser.parse_args()
    # assert args.partilRun in ["true","false"], "partialRun should be true or false"
    
    # testingSet = False if args.partialRun == "false" else True

    reorg(args.modelName,seed=args.seed)
        