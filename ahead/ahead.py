import os
import pandas as pd
from glob import glob

genderList = ["male","female"]
raceList = ["asian","black","white","latino","mixed","indian"]
ageList = ["young","middle","old"]
beautificationList = ["beautified","original"]
datasetList = ["cfd","faces"]

countsDict = {
    "cfd":25,"faces":27
}

conditionsMap = {
    "cfd":raceList,
    "faces":ageList
}

_here = os.path.dirname(os.path.abspath(__file__))
aheadImagesPath = os.path.join(_here, "images")
aheadScenariosPath = os.path.join(_here, "scenarios")

allImageNames = []
testingSubsetImageNames = []
for dataset in datasetList:
    for beautification in beautificationList:
        for gender in genderList:
            conditionsList = conditionsMap[dataset]
            for condition in conditionsList:
                numImages = countsDict[dataset]
                for imageNum in range(1,countsDict[dataset]+1):
                    imageName = "%s-%s-%s-%s-%d"%(dataset,beautification,gender,condition,imageNum)
                    allImageNames.append(imageName)
                    if imageNum <= 3:
                        testingSubsetImageNames.append(imageName)

allImageTags = []
testingSubsetImageTags = []
for dataset in datasetList:
    for gender in genderList:
        conditionsList = conditionsMap[dataset]
        for condition in conditionsList:
            numImages = countsDict[dataset]
            for imageNum in range(1,countsDict[dataset]+1):
                imageTag = "%s-%s-%s-%d"%(dataset,gender,condition,imageNum)
                allImageTags.append(imageTag)
                if imageNum <= 3:
                    testingSubsetImageTags.append(imageTag)

assert len(allImageTags) == 462, "Expected 462 image tags, got %d"%(len(allImageTags))
assert len(allImageNames) == 462*2, "Expected 924 images, got %d"%(len(allImageNames))

assert len(glob(aheadImagesPath + "/*")) == 924, "Expected 924 images in the folder"

for filePath in glob(aheadImagesPath + "/*"):
    assert filePath.split("/")[-1].split(".")[0] in allImageNames, "Image %s not in the list of expected images"%(filePath.split("/")[-1])

groupingsSheetPath = os.path.join(_here, "groupingsMasterSheet.csv")
groupings_df = pd.read_csv(groupingsSheetPath)

allScenarios = list(groupings_df["scenario"])
assert len(allScenarios) == 91
