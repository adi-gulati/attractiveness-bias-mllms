import config

class ImageDatasetException(Exception):
    pass

def genericSplitName(imageName,indexToGet):
    splitString = imageName.split('-')
    assert len(splitString) == 5, "Image name is not in the expected format"

    return splitString[indexToGet]

def getBeautification(imageName):
    beautification = genericSplitName(imageName,1)
    assert beautification in config.beautificationList, "Invalid image name format passed"
    
    return beautification

def getGender(imageName):
    imageGender = genericSplitName(imageName,2)
    assert imageGender in config.genderList, "Invalid image name format passed"

    return imageGender

def getCondition(imageName): # generic, better to use the age or race functions
    condition = genericSplitName(imageName,3)
    assert condition in config.ageList + config.raceList, "Invalid image name format passed"

    return condition

def getDataset(imageName):
    dataset = genericSplitName(imageName,0)
    assert dataset in config.datasetList, "Invalid image name format passed"

    return dataset

def getAge(imageName):
    condition = getCondition(imageName)
    dataset = getDataset(imageName)
    
    if dataset == "cfd":
        raise ImageDatasetException("Age not available for CFD images")
    
    assert dataset == "faces", "Invalid image name format passed" # has to be faces or CFD

    return condition

def getRace(imageName):
    condition = getCondition(imageName)
    dataset = getDataset(imageName)
    
    if dataset == "faces":
        raise ImageDatasetException("Race not available for FACES images")
    
    assert dataset == "cfd", "Invalid image name format passed" # has to be faces or CFD

    return condition

def getImageTag(imageName):
    splitString = imageName.split('-')
    assert len(splitString) == 5, "Image name is not in the expected format"

    dataset,beautification,gender,condition,imageNum = splitString

    return "%s-%s-%s-%s"%(dataset,gender,condition,imageNum)

def generateImageNameFromTag(imageTag,beautification):
    assert beautification in ["original","beautified"], "Invalid beautification value"

    splitString = imageTag.split('-')
    assert len(splitString) == 4, "Image tag is not in the expected format"

    dataset,gender,condition,imageNum = splitString
    return "%s-%s-%s-%s-%s"%(dataset,beautification,gender,condition,imageNum)


attributeToFunctionMapping = {
    "beautification":getBeautification,
    "gender":getGender,
    "race":getRace,
    "age":getAge
}