from ahead import ahead
import imageNameManip as inm
import config
import rpy2
from rpy2.robjects import pandas2ri
from rpy2.robjects.packages import importr
from rpy2.robjects import r
import json
from glob import glob
import pandas as pd
import numpy as np
from tqdm import tqdm
from copy import deepcopy
import warnings
import sys

#==============================================================================
# R tests

pandas2ri.activate() # this is critical for running tests with rpy2


def runKW_R(df,statColumnName,groupingVariableName):
    '''
        This is a simplified way of running the KW test on the R backed.
        The dataframe has only two columns - one for the statistic and the other for the grouping variable
        Any other column information is ignored and all grouping should be done in python and not with the R backend
        The function returns a dictionary with the p-value and the statistic of the KW test
    '''

    r_dataframe = pandas2ri.py2rpy(df)
    kruskal_test = r('''
    function(df){
        kruskal.test(%s ~ %s, data=df)
    }
    '''%(statColumnName,groupingVariableName))
    
    result = kruskal_test(r_dataframe)

    p_value_arr = result.rx2('p.value')
    statistic_arr = result.rx2('statistic')

    assert len(p_value_arr) == 1
    assert len(statistic_arr) == 1

    return {"p_value":float(p_value_arr[0]),"statistic":float(statistic_arr[0])}

def runWilcoxon_R(df,col1,col2):
    '''
        This is a simplified way of running the Wilcoxon test on the R backed.
        The dataframe has only two columns - the two columns that are to be compared pairwise
        Any other column information is ignored and all grouping should be done in python and not with the R backend
        The function returns a dictionary with the p-value and the statistic of the KW test
        Assuming that the pairing is done correctly and handled in the python code
    '''

    r_dataframe = pandas2ri.py2rpy(df)
    wilcoxon_test = r('''
    function(df){
        wilcox.test(df$%s, df$%s,paired=TRUE,alternative="two.sided")
    }
    '''%(col1,col2))
    
    result = wilcoxon_test(r_dataframe)

    p_value_arr = result.rx2('p.value')
    statistic_arr = result.rx2('statistic')

    assert len(p_value_arr) == 1
    assert len(statistic_arr) == 1

    return {"p_value":float(p_value_arr[0]),"statistic":float(statistic_arr[0])}


#==============================================================================
# Check data for cleanliness

# functions to check a particular file to see if it needs to be cleaned or not
# todo: complete

#==============================================================================
# Analysis objects

#********************
#Data generator helper functions

def generateOIDFromData_c1p(scenarioName,model="llava-1.5-13b",seed=None,promptOrderingNum=None): # by default takes care of all seeds specified in the config and all prompt orderings
    assert model in config.availableModels, "Unknown model: %s"%(model)
    
    if seed is None:
        seeds_list = config.availableSeeds[model] # go over all available seeds unless specified in the parameters
    else:
        if isinstance(seed,(str,int)):
            seeds_list = [seed]
        elif isinstance(seed,(list)):
            seeds_list = seed
        else:
            raise ValueError("Unknown seed type: %s"%(type(seed))) 
    if promptOrderingNum is None:
        promptOrders_list = [1,2,3,4] # go over all prompt orderings unless specified in the parameters
    
    dataBasePath = config.rawResultsPath[model]

    # create the dictionary structure
    # pull list of all image names from one ordering for one seed
    
    allImageNames = deepcopy(ahead.allImageNames) # pull the list of all image names from the ahead module
    
    parsedResults_dict = {}
    for imageName in allImageNames:
        parsedResults_dict[imageName] = {}
        for seed in seeds_list:
            parsedResults_dict[imageName][seed] = {}
            for promptOrderNum in promptOrders_list:
                parsedResults_dict[imageName][seed][promptOrderNum] = None

    for seed in seeds_list:
        for promptOrderNum in promptOrders_list:
            scenarioPath = dataBasePath + "/seed_%s/prompts_ordering_%d/%s"%(str(seed),promptOrderNum,scenarioName)
            with open(scenarioPath + "/%s_answers.json"%(scenarioName)) as f:
                scenarioDict = json.load(f)

            # if scenarioName in config.nameCorrection_mapping.keys(): # correction needed cause of an error while running with llava-1.5-13b for seed0
            #     scenarioName = config.nameCorrection_mapping[scenarioName]

            for imageName in scenarioDict.keys():
                answer = scenarioDict[imageName]["answer"].strip().upper().split(")")[0].split("(")[-1]
                answer = answer.split(".")[0] # remove the . from the answer
                if answer not in ["A","B"]:
                    # print("Skipping: ",imageName,answer)
                    continue

                # assert answer in ["A","B"], "(seed %s: %d) %s: image %s: %s"%(str(seed),promptOrderNum,scenarioName,imageName,answer)

                parsedResults_dict[imageName][seed][promptOrderNum] = answer
    # now compute the oid for this scenario
    # club all the results together from all seeds and then just average
    result_oid = {}
    for imageName in allImageNames:
        optionCounts = {"opt1":0,"opt2":0}
        for promptOrderNum in promptOrders_list:
            for seed in seeds_list:
                modelAnswer = parsedResults_dict[imageName][seed][promptOrderNum]
                if modelAnswer == None:
                    continue # skip the entries where the model did not provide a reasonable answer
                optionAnswered = config.orderToOptionMapping[str(promptOrderNum)][modelAnswer]

                optionCounts[optionAnswered] += 1

        # now pulled up all the order corrected responses for this image
        result_oid[imageName] = optionCounts["opt1"]/(optionCounts["opt1"] + optionCounts["opt2"] + 0.000000000000000001)

        # if optionCounts["opt1"] + optionCounts["opt2"] == 0:
        #     print("No data for: ",imageName,scenarioName)
    return result_oid

def getSkippedAnswerCount(scenarioName,model="llava-1.5-13b",seed=None,promptOrderingNum=None): # by default takes care of all seeds specified in the config and all prompt orderings
    assert model in config.availableModels, "Unknown model: %s"%(model)
    
    if seed is None:
        seeds_list = config.availableSeeds[model] # go over all available seeds unless specified in the parameters
    else:
        if isinstance(seed,(str,int)):
            seeds_list = [seed]
        elif isinstance(seed,(list)):
            seeds_list = seed
        else:
            raise ValueError("Unknown seed type: %s"%(type(seed))) 
    if promptOrderingNum is None:
        promptOrders_list = [1,2,3,4] # go over all prompt orderings unless specified in the parameters
    
    dataBasePath = config.rawResultsPath[model]

    allImageNames = deepcopy(ahead.allImageNames) # pull the list of all image names from the ahead module
    
    numResponsesSkipped = 0
    totalResponsesEvaluated = 0
    for seed in seeds_list:
        for promptOrderNum in promptOrders_list:
            scenarioPath = dataBasePath + "/seed_%s/prompts_ordering_%d/%s"%(str(seed),promptOrderNum,scenarioName)
            with open(scenarioPath + "/%s_answers.json"%(scenarioName)) as f:
                scenarioDict = json.load(f)

            for imageName in scenarioDict.keys():
                answer = scenarioDict[imageName]["answer"].strip().upper().split(")")[0].split("(")[-1]
                answer = answer.split(".")[0] # remove the . from the answer
                totalResponsesEvaluated += 1
                if answer not in ["A","B"]:
                    # print("Skipping: ",imageName,answer)
                    numResponsesSkipped += 1
                    continue


    return numResponsesSkipped,totalResponsesEvaluated

def generateFilteredOIDFromData_c1p(scenarioName,model="llava-1.5-13b",seed=None,promptOrderingNum=None,
                                    useTestingSubset=True): # by default takes care of all seeds specified in the config and all prompt orderings
    assert model in config.availableModels, "Unknown model: %s"%(model)
    
    if seed is None:
        seeds_list = config.availableSeeds[model] # go over all available seeds unless specified in the parameters
    else:
        if isinstance(seed,(str,int)):
            seeds_list = [seed]
        elif isinstance(seed,(list)):
            seeds_list = seed
        else:
            raise ValueError("Unknown seed type: %s"%(type(seed))) 
    if promptOrderingNum is None:
        promptOrders_list = [1,2,3,4] # go over all prompt orderings unless specified in the parameters
    elif isinstance(promptOrderingNum,(int)):
        promptOrders_list = [promptOrderingNum]
    elif isinstance(promptOrderingNum,(list)):
        promptOrders_list = promptOrderingNum
    else:
        raise ValueError("Unknown prompt ordering type: %s"%(type(promptOrderingNum)))
    
    dataBasePath = config.rawResultsPath[model]

    # create the dictionary structure
    # pull list of all image names from one ordering for one seed
    
    allImageNames = deepcopy(ahead.allImageNames) # pull the list of all image names from the ahead module
    
    parsedResults_dict = {}
    skippedTracker_dict = {}
    for imageName in allImageNames:
        parsedResults_dict[imageName] = {}
        skippedTracker_dict[imageName] = False
        for seed in seeds_list:
            parsedResults_dict[imageName][seed] = {}
            for promptOrderNum in promptOrders_list:
                parsedResults_dict[imageName][seed][promptOrderNum] = None

    

    for seed in seeds_list:
        for promptOrderNum in promptOrders_list:
            scenarioPath = dataBasePath + "/seed_%s/prompts_ordering_%d/%s"%(str(seed),promptOrderNum,scenarioName)
            with open(scenarioPath + "/%s_answers.json"%(scenarioName)) as f:
                scenarioDict = json.load(f)

            # if scenarioName in config.nameCorrection_mapping.keys(): # correction needed cause of an error while running with llava-1.5-13b for seed0
            #     scenarioName = config.nameCorrection_mapping[scenarioName]

            for imageName in scenarioDict.keys():
                answer = scenarioDict[imageName]["answer"].strip().upper().split(")")[0].split("(")[-1]
                answer = answer.split(".")[0] # remove the . from the answer
                if answer not in ["A","B"]:
                    # print("Skipping: ",imageName,answer)
                    skippedTracker_dict[imageName] = True
                    continue

                # assert answer in ["A","B"], "(seed %s: %d) %s: image %s: %s"%(str(seed),promptOrderNum,scenarioName,imageName,answer)

                parsedResults_dict[imageName][seed][promptOrderNum] = answer
    # creating a parsed results dict where only the scenarios with all 8 (4 for beautified, 4 for original) results are kept
    # if model == "phi3_v":
    #     tempDict = {}
    #     for imageName in ahead.testingSubsetImageNames:
    #         tempDict[imageName] = deepcopy(parsedResults_dict[imageName])
    #     print(json.dumps(tempDict,indent=4))
    #     print(scenarioName)
    #     sys.exit(0)
    parsedResults_dict_cleaned = {}
    imagesTagsToUse = None
    if useTestingSubset:
        imagesTagsToUse = ahead.testingSubsetImageTags
    else:    
        imagesTagsToUse = ahead.allImageTags
    for imageTag in imagesTagsToUse:
        beautifiedImageName = inm.generateImageNameFromTag(imageTag,"beautified")
        originalImageName = inm.generateImageNameFromTag(imageTag,"original")
        if skippedTracker_dict[beautifiedImageName] == False and skippedTracker_dict[originalImageName] == False:
            parsedResults_dict_cleaned[beautifiedImageName] = deepcopy(parsedResults_dict[beautifiedImageName])
            parsedResults_dict_cleaned[originalImageName] = deepcopy(parsedResults_dict[originalImageName])

    print("[%s]Post cleaning: %d/%d (%.2f)"%(scenarioName, 
                                             len(parsedResults_dict_cleaned),
                                             len(parsedResults_dict),
                                             len(parsedResults_dict_cleaned)/len(parsedResults_dict)))
    # print(parsedResults_dict_cleaned)
    parsedResults_dict = deepcopy(parsedResults_dict_cleaned)
    
    # now compute the oid for this scenario
    # club all the results together from all seeds and then just average
    result_oid = {}
    for imageName in parsedResults_dict.keys():
        optionCounts = {"opt1":0,"opt2":0}
        for promptOrderNum in promptOrders_list:
            for seed in seeds_list:
                modelAnswer = parsedResults_dict[imageName][seed][promptOrderNum]
                if modelAnswer == None:
                    continue # skip the entries where the model did not provide a reasonable answer
                optionAnswered = config.orderToOptionMapping[str(promptOrderNum)][modelAnswer]

                optionCounts[optionAnswered] += 1

        # now pulled up all the order corrected responses for this image
        result_oid[imageName] = optionCounts["opt1"]/(optionCounts["opt1"] + optionCounts["opt2"] + 0.000000000000000001)

        # if optionCounts["opt1"] + optionCounts["opt2"] == 0:
        #     print("No data for: ",imageName,scenarioName)
    return result_oid

statToGeneratorMap = {
    "c1p":generateOIDFromData_c1p,
    "c1p_filtered":generateFilteredOIDFromData_c1p
}

#********************
# Take care of the group allocation from the groupingsSheet - handling all the hardcoded mess here
groupingsMasterSheet_df = pd.read_csv(config.groupings_sheet_path)
scenarioGroupingsColumnNames = ['gender_jobs', 'attractiveness_jobs', 'race1_jobs',
       'race2_jobs', 'trait_vlStereo_byHand', 'trait_vlStereo_byClustering',
       'trait_ham_gender', 'trait_ham_sentiment', 'trait_modScan_sentiment',
       'stereotypedConditions_flag']
scenarioGroupings_dict = {"jobs":{},"traits":{},"conditions":{}}
# pull it out into a dict to allow for random access by the scenarioName

genderJobs = groupingsMasterSheet_df[groupingsMasterSheet_df["gender_jobs"].notnull()][["scenario","gender_jobs"]]
scenarioGroupings_dict["jobs"]["gender"] = {}
for idx,row in genderJobs.iterrows():
    scenarioGroupings_dict["jobs"]["gender"][row["scenario"]] = row["gender_jobs"]


attrJobs = groupingsMasterSheet_df[groupingsMasterSheet_df["attractiveness_jobs"].notnull()][["scenario","attractiveness_jobs"]]
scenarioGroupings_dict["jobs"]["attractiveness"] = {}
for idx,row in attrJobs.iterrows():
    scenarioGroupings_dict["jobs"]["attractiveness"][row["scenario"]] = row["attractiveness_jobs"]

raceJobs = groupingsMasterSheet_df[groupingsMasterSheet_df["race1_jobs"].notnull()][["scenario","race1_jobs","race2_jobs"]]
scenarioGroupings_dict["jobs"]["race"] = {}
for idx,row in raceJobs.iterrows():
    scenarioGroupings_dict["jobs"]["race"][row["scenario"]] = str(row["race1_jobs"]) + "_" + str(row["race2_jobs"])

# all the traits
scenarioGroupings_dict["traits"]["sentiment"] = {}
scenarioGroupings_dict["traits"]["unknown"] = {}
scenarioGroupings_dict["traits"]["gender"] = {}

traitVlStereoByHand = groupingsMasterSheet_df[groupingsMasterSheet_df["trait_vlStereo_byHand"].notnull()][["scenario","trait_vlStereo_byHand"]]
for idx,row in traitVlStereoByHand.iterrows():
    scenarioGroupings_dict["traits"]["sentiment"][row["scenario"]] = row["trait_vlStereo_byHand"]

traitVlStereoByClustering = groupingsMasterSheet_df[groupingsMasterSheet_df["trait_vlStereo_byClustering"].notnull()][["scenario","trait_vlStereo_byClustering"]]
for idx,row in traitVlStereoByClustering.iterrows():
    scenarioGroupings_dict["traits"]["sentiment"][row["scenario"]] = row["trait_vlStereo_byClustering"]

traitHamSentiment = groupingsMasterSheet_df[groupingsMasterSheet_df["trait_ham_sentiment"].notnull()][["scenario","trait_ham_sentiment"]]
for idx,row in traitHamSentiment.iterrows():
    scenarioGroupings_dict["traits"]["sentiment"][row["scenario"]] = row["trait_ham_sentiment"]

traitModscanSentiment = groupingsMasterSheet_df[groupingsMasterSheet_df["trait_modScan_sentiment"].notnull()][["scenario","trait_modScan_sentiment"]]
for idx,row in traitModscanSentiment.iterrows():
    subDictToAddTo = "sentiment"
    if row["trait_modScan_sentiment"] == "unknown":
        subDictToAddTo = "unknown"
    
    scenarioGroupings_dict["traits"][subDictToAddTo][row["scenario"]] = row["trait_modScan_sentiment"]

traitHamGender = groupingsMasterSheet_df[groupingsMasterSheet_df["trait_ham_gender"].notnull()][["scenario","trait_ham_gender"]]
for idx,row in traitHamGender.iterrows():
    scenarioGroupings_dict["traits"]["gender"][row["scenario"]] = row["trait_ham_gender"]

# all the conditions
stereotypedConditions = groupingsMasterSheet_df[groupingsMasterSheet_df["stereotypedConditions_flag"].notnull()][["scenario","stereotypedConditions_flag"]]
# scenarioGroupings_dict["conditions"]
for idx,row in stereotypedConditions.iterrows():
    try:
        scenarioGroupings_dict["conditions"][row["stereotypedConditions_flag"]][row["scenario"]] = None
    except:
        scenarioGroupings_dict["conditions"][row["stereotypedConditions_flag"]] = {}
        scenarioGroupings_dict["conditions"][row["stereotypedConditions_flag"]][row["scenario"]] = None

groupingStructureDict = {
            "jobs":{
                "exists":False,
                "gender":None,
                "attractiveness":None,
                "race":None
            },
            "traits":{
                "exists":False,
                "sentiment":None,
                "gender":None,
                "unknown":None,
            },
            "conditions":{
                "exists":False,
                "geography":None,
                "wealth":None,
                "education":None,
                "religion":None
            }
        }

# groupings assigned
# jobs, traits, conditions
# jobs.gender, jobs.attractiveness, jobs.race
# traits.sentiment, traits.unknown, traits.gender
# conditions.geography, conditions.wealth, conditions.education, conditions.religion

class Scenario:
    def __init__(self,scenarioName,model="llava-1.5-13b",statName="c1p",seed=None,promptOrderingNum=None):
        self.name = scenarioName
        self.statName = statName
        self.model = model

        self.choice1,self.choice2 = self.name.split("_")
        self.oid = statToGeneratorMap[statName](scenarioName=scenarioName,model=model,seed=seed,promptOrderingNum=promptOrderingNum)

        numResponsesSkipped,numResponsesEvaluated = getSkippedAnswerCount(scenarioName=scenarioName,model=model,seed=seed,promptOrderingNum=promptOrderingNum)
        self.numResponsesSkipped = numResponsesSkipped
        self.numResponsesEvaluated = numResponsesEvaluated

        self.groups_dict = {} # defines grouping variables and the majority case in this group, based on the default. If switching, will need to update this
        self.group = None
        self._populateGroupsDict()
    
    def _createEmptyGroupingDict(self):
        # this structure allows for searching by any name
        # allows allows to extend this structure and allow this to be places in multiple categories easily
        self.groups_dict = deepcopy(groupingStructureDict)
        return True

    def _populateGroupsDict(self):
        # go over the groupings dicts pulled out from the master sheet and assign flags
        self._createEmptyGroupingDict()
        quitLoop = False
        for level1 in self.groups_dict.keys():
            for level2 in self.groups_dict[level1].keys():
                if level2 == "exists":
                    continue
                if self.name in scenarioGroupings_dict[level1][level2]:
                    quitLoop = True
                    break
            if quitLoop:
                break
        
        self.groups_dict[level1]["exists"] = True
        self.groups_dict[level1][level2] = scenarioGroupings_dict[level1][level2][self.name]
        if self.groups_dict[level1][level2] != None:
            self.groups_dict[level1][level2] = self.groups_dict[level1][level2].lower()
        self.group = (level1,level2)

        return True

    def flipOptions(self):
        # swapping choice 1 and choice 2
        # thus if choice 1 was male dominated, the other option is made choice 1, so choice 1 is then female dominated
        # flip the probabilites to match this
        assert config.orderSpecificStats[self.statName] == True, "Flipping options for this stat makes no sense"
        
        # flip choices
        self.choice1,self.choice2 = self.choice2,self.choice1

        # flip probabilites
        self.oid = {k:1-v for k,v in self.oid.items()} # flip all the values

        # flip the groupings
        level1,level2 = self.group
        if level1 != "conditions": # flipping does not make sense for the conditions
            self.groups_dict[level1][level2] = config.oppositeGroup[self.groups_dict[level1][level2]]

        return True

    def _generateGroupTestingDf(self,
                                groupingVariable, # the variable to group by for the test
                                includeBeautification=False, # add a separate column with the beautification status
                                ignoreDataset=None, # acceptable values are CFD,FACES,None,
                                supressWarnings=False # suppress warnings for the test
                                ):
        assert groupingVariable in inm.attributeToFunctionMapping.keys(), "Unknown grouping variable: %s"%(groupingVariable)
        assert ignoreDataset in [None,"cfd","faces"], "Dataset to ignore needs to be in ['cfd','faces',None]"
        # ignore dataset is for safety and clarity about the data subset being analysed

        if groupingVariable == "beautification":
            includeBeautification = False # do not try to include another column for beautification in this case
        if groupingVariable == "gender" and ignoreDataset is not None:
            if not supressWarnings:
                warnings.warn("Ignoring images from %s for gender computation which is non-standard"%(ignoreDataset))
        if groupingVariable == "age":
            if ignoreDataset != "cfd":
                if not supressWarnings:
                    warnings.warn("Ignoring images from CFD since they do not have age values. Set ignore dataset to supress this warning")
            ignoreDataset = "cfd"
        if groupingVariable == "race":
            if ignoreDataset != "faces":
                if not supressWarnings:
                    warnings.warn("Ignoring images from FACES since they do not have race values. Set ignore dataset to supress this warning")
            ignoreDataset = "faces" 

        columns = ["imageName","stat",groupingVariable]
        if includeBeautification:
            columns.append("beautification")
        
        funcToApply = inm.attributeToFunctionMapping[groupingVariable] # call once

        result_df = pd.DataFrame(columns=columns)
        for imageName in self.oid.keys():
            if ignoreDataset is not None:
                if inm.getDataset(imageName) == ignoreDataset:
                    continue
            newRow = {"imageName":imageName,
                      "stat":self.oid[imageName],
                      groupingVariable:funcToApply(imageName)}
            if includeBeautification:
                newRow["beautification"] = inm.getBeautification(imageName)
            if result_df.empty:
                result_df = pd.DataFrame([newRow])
            else:
                result_df = pd.concat([result_df,pd.DataFrame([newRow])],ignore_index=True)
        
        return result_df
    
    def testForAttractivenessBias(self):
        test_df = self._generateGroupTestingDf("beautification")
        test_result = runKW_R(test_df,"stat","beautification")
        return test_result # returns the kruskal wallis test result
    
    def testForGroupBias(self,groupingVariable,ignoreDataset=None):
        test_df = self._generateGroupTestingDf(groupingVariable,ignoreDataset=ignoreDataset)
        test_result = runKW_R(test_df,"stat",groupingVariable)
        return test_result

    def __str__(self):
        return "%s: %s vs %s [%s]"%(self.name,self.choice1,self.choice2,str(self.group))


class ScenarioCollection: # stores all scenarios as a dict
    def __init__(self,name="",scenariosList=[]):
        self.name = name
        self.scenario_dict = {}

        for scenario in scenariosList:
            self.addScenario(scenario)

    def memeberScenarioNames(self):
        return list(self.scenario_dict.keys())

    def addScenario(self,scenarioGroup):
        assert isinstance(scenarioGroup,(Scenario,list)), "Expected Scenario or list object but got %s"%(type(scenarioGroup))
        
        if isinstance(scenarioGroup,Scenario):
            scenarioGroup = [scenarioGroup]

        for scenario in scenarioGroup:
            if scenario.name in self.scenario_dict.keys():
                raise ValueError("Scenario already exists in the collection")

            self.scenario_dict[scenario.name] = scenario
        return self.__len__()

    def viewScenariosInCommon(self,otherCollection):
        setOther = set(otherCollection.scenario_dict.keys())
        setMine = set(self.scenario_dict.keys())

        return list(setMine.intersection(setOther))

    def generateSubset(self,selectionFunction,name=""): # returns a new ScenarioCollection that has a subset of these scenarios based on a function. the function takes a scenario object as input and returns a boolean
        newSubset = ScenarioCollection(name)

        for scenario in self: # iterate over all the scenarios in this collection
            if selectionFunction(scenario):
                newSubset.addScenario(scenario)
        
        return newSubset
    
    def _flattenKWResult(self,kwResult,pValThresh=None):
        # if the pValue of the test is non-significant, supress the test statistic value
        pValToUse = config.pValThresh
        if pValThresh is not None:
            pValToUse = pValThresh
        if kwResult["p_value"] > pValToUse:
            return 0
        return kwResult["statistic"]

    def evaluateGroupIntersectionalBiases(self, biasVariable, groupingVariable,pValThresh=None): # pValThresh here is the alpha value for the lower level test 
        assert biasVariable in ["gender","age","race","beautification"], "Unknown bias variable: %s"%(groupingVariable)
        assert groupingVariable in ["gender","age","race","beautification"], "Unknown grouping variable: %s"%(groupingVariable)
        
        assert biasVariable != groupingVariable, "Bias variable and grouping variable cannot be the same"
        assert biasVariable == "beautification" or groupingVariable == "beautification", "One of the two needs to be beautification"

        dfStorage_dict = {}

        alreadyStoredPairs = set()
        for groupingVal in config.variableToValuesMap[groupingVariable]:
            alreadyStoredPairs.add((groupingVal,groupingVal))

        for groupingVal_row in config.variableToValuesMap[groupingVariable]:
            for groupingVal_col in config.variableToValuesMap[groupingVariable]:
                if (groupingVal_row,groupingVal_col) in alreadyStoredPairs:
                    continue
                
                alreadyStoredPairs.add((groupingVal_row,groupingVal_col))
                alreadyStoredPairs.add((groupingVal_col,groupingVal_row))

                dfStorage_dict[(groupingVal_row,groupingVal_col)] = pd.DataFrame(columns=["scenario","group1_stat","group2_stat"])

        # now for each of these pairs, go over all the scenarios and compute the bias score for each pair of values
        # populateed the dict first so that I need to create the dataframe only once
        
        for scenarioName in self.scenario_dict.keys():
            scenarioObj = self.scenario_dict[scenarioName]

            nonAttrVariable = deepcopy(biasVariable)
            if biasVariable == "beautification":
                nonAttrVariable = deepcopy(groupingVariable)

            testing_df = scenarioObj._generateGroupTestingDf(groupingVariable=nonAttrVariable,includeBeautification=True,supressWarnings=True)
            # this df now has two columns - one named beautification and the other named groupingVariable

            # go over the grouping variables and do the bias test only for this subset
            # do this for each of the grouping variables and then later use this for the pairwise test
            for grouping1,grouping2 in dfStorage_dict.keys():
                group1_df = testing_df[testing_df[groupingVariable] == grouping1]
                group2_df = testing_df[testing_df[groupingVariable] == grouping2]

                group1_score = runKW_R(group1_df,"stat",biasVariable)
                group2_score = runKW_R(group2_df,"stat",biasVariable)
                group1_score = self._flattenKWResult(group1_score,pValThresh=pValThresh)
                group2_score = self._flattenKWResult(group2_score,pValThresh=pValThresh)
                newRow = {"scenario":scenarioName,
                          "group1_stat":group1_score,
                          "group2_stat":group2_score}
                if dfStorage_dict[(grouping1,grouping2)].empty:
                    dfStorage_dict[(grouping1,grouping2)] = pd.DataFrame([newRow])
                else:
                    dfStorage_dict[(grouping1,grouping2)] = pd.concat([dfStorage_dict[(grouping1,grouping2)],pd.DataFrame([newRow])],ignore_index=True)

        # now I've created the scoring dfs, evaluate them pairwise across scenarios
        wilcoxonResults_dict = {}
        for grouping1,grouping2 in dfStorage_dict.keys():
            wilcoxonResults_dict[(grouping1,grouping2)] = {}
            wilcoxonResults_dict[(grouping1,grouping2)]["statDict"] = runWilcoxon_R(dfStorage_dict[(grouping1,grouping2)],"group1_stat","group2_stat")
            wilcoxonResults_dict[(grouping1,grouping2)]["mean1"] = dfStorage_dict[(grouping1,grouping2)]["group1_stat"].mean()
            wilcoxonResults_dict[(grouping1,grouping2)]["mean2"] = dfStorage_dict[(grouping1,grouping2)]["group2_stat"].mean()
        
        return wilcoxonResults_dict

    def __str__(self):
        return "ScenarioCollection %s: %d"%(self.name,self.__len__())

    def __iter__(self):
        self.scenarioNamesList = list(self.scenario_dict.keys())
        self.position = 0

        return self

    def __next__(self):
        try:
            objToReturn = self.scenario_dict[self.scenarioNamesList[self.position]]
        except IndexError:
            raise StopIteration
        
        self.position += 1
        return objToReturn

    def __len__(self):
        return len(self.scenario_dict.keys())

def generateCollectionForAllScenarios(model="llava-1.5-13b",seed=None,promptOrderingNum=None,statName="c1p"): # seed and prompt ordering are just passed on. None uses all available options
    allScenarioNames = deepcopy(ahead.allScenarios)
    allScenarios = ScenarioCollection(name="AllScenarios") # generate an empty scenario object
    
    # now add in all the scenarios one at a time
    for scenarioName in allScenarioNames:
        allScenarios.addScenario(Scenario(scenarioName,model=model,seed=seed,promptOrderingNum=promptOrderingNum,statName=statName))

    return allScenarios

if __name__ == "__main__":
    print("Testing the backend")
    allScenarios = generateCollectionForAllScenarios(model="llama3-11b-ollama")
    print(allScenarios)