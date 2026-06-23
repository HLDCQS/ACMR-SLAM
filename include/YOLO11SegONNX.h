#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>
#include <memory>

#include <onnxruntime_cxx_api.h>

namespace ORB_SLAM3 {

class Y11SegONNXRuntime {
public:
    Y11SegONNXRuntime(const std::string& onnx_path, int inW = 320, int inH = 320);
    ~Y11SegONNXRuntime();

    bool IsOk() const { return mOk; }

    cv::Mat InferMask(const cv::Mat& imBGR);

    cv::Mat InferDummy(const cv::Mat& imBGR);

    void SetConf(float conf) { mConfThres = conf; }
    void SetIou(float iou) { mIouThres = iou; }

    void SetDynamicClassIds(const std::vector<int>& ids) { mDynClassIds = ids; }

private:
    struct Det {
        float x1 = 0.f;
        float y1 = 0.f;
        float x2 = 0.f;
        float y2 = 0.f;   
        float score = 0.f;
        int cls_id = -1;  
        std::vector<float> coef; 
    };

    void LetterboxBGR(const cv::Mat& srcBGR, cv::Mat& dstBGR,
                      float& r, int& dw, int& dh, int& newW, int& newH) const;

    static inline float Sigmoid(float x);
    static inline float MaybeSigmoid(float x);
    static float IoU(const Det& a, const Det& b);
    static std::vector<int> NMS(const std::vector<Det>& dets, float iou_thres);

private:
    bool mOk = false;

    int mInW = 320;
    int mInH = 320;

    int mMaskDim = 32;

    std::vector<int> mDynClassIds = {0, 14, 15, 16}; // person,bird,cat,dog

    float mConfThres = 0.25f;
    float mIouThres  = 0.45f;

    Ort::Env mEnv;
    std::unique_ptr<Ort::Session> mpSession;
    Ort::SessionOptions mSessOpt;
    Ort::MemoryInfo mMemInfo;

    std::vector<std::string> mInputNamesStr;
    std::vector<std::string> mOutputNamesStr;
    std::vector<const char*> mInputNames;
    std::vector<const char*> mOutputNames;

    // debug
    int mDbgId = 0;
};

} // namespace ORB_SLAM3
