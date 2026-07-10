#include <iostream>
#include <vector>
#include <functional>
#include <queue>
#include <cmath>
using namespace std;

#define DirectForward 0
#define OppositeForward 1

struct kernel;
struct network;
#ifndef B64T
typedef double TrainPresType;
#else
typedef float  TrainPresType;
#endif

struct kernel
{
    TrainPresType weight = 0.1;
    TrainPresType constant = 0.0;
    
    TrainPresType vel_w = 0.0;
    TrainPresType vel_b = 0.0;
    TrainPresType globalRes = 0.1;
    TrainPresType k = 0.5;
    TrainPresType speedMax = 1.0;
    TrainPresType lr = 0.01;
    
    TrainPresType lastLoss = 1e10;
    TrainPresType lastWeight = 0.1;
    TrainPresType lastConstant = 0.0;
    
    vector<TrainPresType> input;
    vector<TrainPresType> output;
    
    TrainPresType operator() (TrainPresType x) noexcept
    {
        input = {x};
        output = {weight * x + constant};
        return output[0];
    }
    
    vector<TrainPresType> operator() (vector<TrainPresType> x) noexcept
    {
        input.clear();
        output.clear();
        for (TrainPresType& t : x)
        {
            input.push_back(t);
            output.push_back(weight * t + constant);
        }
        return output;
    }
    
    inline vector<TrainPresType> fixing(vector<TrainPresType> exc, TrainPresType LearnRate)
    {
        float SumCoefficient = 0.0, SumConstants = 0.0;
        float totalLoss = 0.0;
        
        for (int index = 0; index < (int)exc.size(); index ++)
        {
            TrainPresType delta = exc[index] - output[index];
            SumCoefficient += 2 * delta * input[index];
            SumConstants   += 2 * delta;
            totalLoss += delta * delta;
        }
        
        float g_w = SumCoefficient / exc.size();
        float g_b = SumConstants / exc.size();
        float currentLoss = totalLoss / exc.size();
        
        lr = LearnRate;
        
        if (currentLoss > lastLoss) {
            weight = lastWeight;
            constant = lastConstant;
            vel_w = vel_w / 3.1415;
            vel_b = vel_b / 3.1415;
            
            lastLoss = currentLoss;
            
            lastWeight = weight;
            lastConstant = constant;
            
        } else {
            {
                float act = g_w;
                float res = globalRes;
                
                vel_w = vel_w * (1.0 - res) + act * lr;
                
                float maxVel = 2.0 * atan(k * abs(vel_w)) / 3.1415 * speedMax;
                if (abs(vel_w) > maxVel) {
                    vel_w = (vel_w > 0) ? maxVel : -maxVel;
                }
                
                weight += vel_w;
            }
            
            {
                float act = g_b;
                float res = globalRes;
                
                vel_b = vel_b * (1.0 - res) + act * lr;
                
                float maxVel = 2.0 * atan(k * abs(vel_b)) / 3.1415 * speedMax;
                if (abs(vel_b) > maxVel) {
                    vel_b = (vel_b > 0) ? maxVel : -maxVel;
                }
                
                constant += vel_b;
            }
            
            lastWeight = weight;
            lastConstant = constant;
            lastLoss = currentLoss;
        }
        
        for (TrainPresType& expected : exc)
        {
            if (weight != 0) {
                expected = (expected - constant) / weight;
            } else {
                expected = 0;
            }
        }
        
        return exc;
    }
};
/*
struct network
{
	typedef pair<kernel*, bool> edge;
	typedef pair<vector<TrainPresType>, kernel*> task;
	typedef pair<kernel, vector<edge>> knl;
	
	public:
		vector<knl> nodeset;
		queue<task> NextHandleKernels;
		
		inline void forward(knl* node, vector<TrainPresType> param, bool direct)
		{
			vector<TrainPresType> _Getter = node->first(param);
			for (auto [tarP, dirP] : node->second)
			{
				if (dirP == direct)
				{
					NextHandleKernels.push(task(param, tarP));
				}
			}
		}
		inline void handle()
		{
			
		}
};
*/


int main()
{
    kernel k;
    k.globalRes = 0.1;
    k.k = 0.5;
    k.speedMax = 3000;
    k.lr = 0.01;
    k.lastLoss = 1e100;
    k.lastWeight = 0.1;
    k.lastConstant = 0.0;

    double w_target = 0.1;
    double b_target = 0.1;

    vector<TrainPresType> xs = {1.0, 2.0, 3.0, 4.0, 5.0};
    vector<TrainPresType> ys;
    for (double x : xs) {
        ys.push_back(w_target * x + b_target);
    }


    for (int epoch = 0; epoch < 500; epoch++) {
        vector<TrainPresType> ys_pred = k(xs);
        k.fixing(ys, k.lr);

        if (epoch % 100 == 0) {
            cout << "Epoch " << epoch
                 << ": w=" << k.weight
                 << ", b=" << k.constant
                 << ", loss=" << k.lastLoss
                 << ", vw=" << k.vel_w
                 << ", vb=" << k.vel_b << endl;
        }
    }

    double test_x = 6.0;
    double target = w_target * 6.0 + b_target;
    cout << "loss: " << abs(k(test_x) - target) << endl;

    return 0;
}
