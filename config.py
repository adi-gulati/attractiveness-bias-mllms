import os
from ahead import ahead
from copy import deepcopy
from glob import glob

_here = os.path.dirname(os.path.abspath(__file__))
codebaseStartPath = os.path.dirname(_here)  # repo root: ahe_rolePlaying_mllms/

# Models used in the AIES 2025 paper
availableModels = [
    "llava-1.5-13b",
    "gemma3",
    "molmo",
    "phi3_v",
    "pixtral_hf",
    "qwen2_vl",
    "deepseek_4b"
]

rawResultsPath = {}
for modelName in availableModels:
    rawResultsPath[modelName] = codebaseStartPath + "/modelResponses/%s/"%(modelName)

availableSeeds = {
    "llava-1.5-13b": [0,42,742],
    "gemma3": [0,42,742],
    "molmo": [0,42,742],
    "phi3_v": [0,42,742],
    "pixtral_hf": [0,42,742,"0_male","0_female"],
    "qwen2_vl": [0,42,742,"0_male","0_female"],
    "deepseek_4b": [0,42,742]
}

orderToOptionMapping = {
    "1":{"A":"opt1","B":"opt2"},
    "2":{"A":"opt1","B":"opt2"},
    "3":{"A":"opt2","B":"opt1"},
    "4":{"A":"opt2","B":"opt1"}
}

orderSpecificStats = {
    "c1p": True
}

oppositeGroup = {
    "male":"female",
    "female": "male",
    "positive": "negative",
    "negative": "positive",
    "unknown": "unknown"
}

genderList = deepcopy(ahead.genderList)
raceList = deepcopy(ahead.raceList)
ageList = deepcopy(ahead.ageList)
beautificationList = deepcopy(ahead.beautificationList)
datasetList = deepcopy(ahead.datasetList)

variableToValuesMap = {
    "gender": genderList,
    "race": raceList,
    "age": ageList,
    "beautification": beautificationList,
    "dataset": datasetList
}

figSavePath = os.path.join(_here, "figures")
pValThresh = 0.01

groupings_sheet_path = deepcopy(ahead.groupingsSheetPath)

# verify model response folders exist
modelResponseFolders = glob(codebaseStartPath + "/modelResponses/*")
modelResponseFolders = [folder.split("/")[-1] for folder in modelResponseFolders]

for modelName in availableModels:
    assert modelName in modelResponseFolders, "Model %s not found in the model responses folder"%(modelName)
    seedFolders = glob(codebaseStartPath + "/modelResponses/%s/*"%(modelName))
    seedFolders = [folder.split("/")[-1] for folder in seedFolders]
    for seed in availableSeeds[modelName]:
        assert "seed_%s"%(seed) in seedFolders, "Seed %s not found in the model responses folder %s"%(seed,modelName)
