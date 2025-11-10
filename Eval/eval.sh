evaltype="single"

testmodel="qwensmall"

judgermodel="judger"

gpu="0,1,2,3,4,5,6,7"

if [ "$evaltype" = "single" ]; then
    nohup python -u singleeval.py --testmodel $testmodel --judgermodel $judgermodel --gpu $gpu > ../Log/$testmodel-single.log 2>&1 &
else
    nohup python -u multieval.py --testmodel $testmodel --judgermodel $judgermodel --gpu $gpu > ../Log/$testmodel-multi.log 2>&1 &
fi
