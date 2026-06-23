#include "YOLO11SegONNX.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include <iostream>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace ORB_SLAM3 {

static inline float clampf(float v, float lo, float hi) {
    return std::max(lo, std::min(v, hi));
}

Y11SegONNXRuntime::Y11SegONNXRuntime(const std::string& onnx_path, int inW, int inH)
    : mInW(inW), mInH(inH),
      mEnv(ORT_LOGGING_LEVEL_WARNING, "y26seg"),
      mMemInfo(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
{
    try {
        mSessOpt.SetIntraOpNumThreads(1);
        mSessOpt.SetInterOpNumThreads(1);
        mSessOpt.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        mpSession = std::make_unique<Ort::Session>(mEnv, onnx_path.c_str(), mSessOpt);

        mInputNamesStr  = mpSession->GetInputNames();
        mOutputNamesStr = mpSession->GetOutputNames();

        mInputNames.clear();
        for (auto& s : mInputNamesStr) mInputNames.push_back(s.c_str());

        mOutputNames.clear();
        for (auto& s : mOutputNamesStr) mOutputNames.push_back(s.c_str());

        if (mInputNames.empty() || mOutputNames.size() < 2) {
            std::cerr << "[Y11SegONNX] invalid IO names, input=" << mInputNames.size()
                      << " output=" << mOutputNames.size() << std::endl;
            mOk = false;
            return;
        }

        std::cout << "[Y11SegONNX] model loaded: " << onnx_path << std::endl;
        std::cout << "[Y11SegONNX] input0=" << mInputNamesStr[0]
                  << ", outputs=" << mOutputNamesStr[0] << "," << mOutputNamesStr[1] << std::endl;

        mOk = true;
    }
    catch (const Ort::Exception& e) {
        std::cerr << "[Y11SegONNX] load failed: " << e.what() << std::endl;
        mOk = false;
    }
}

Y11SegONNXRuntime::~Y11SegONNXRuntime() = default;

inline float Y11SegONNXRuntime::Sigmoid(float x) {
    return 1.f / (1.f + std::exp(-x));
}

inline float Y11SegONNXRuntime::MaybeSigmoid(float x) {
    if (x >= 0.f && x <= 1.f) return x;
    return Sigmoid(x);
}

void Y11SegONNXRuntime::LetterboxBGR(const cv::Mat& srcBGR, cv::Mat& dstBGR,
                                     float& r, int& dw, int& dh, int& newW, int& newH) const
{
    const int srcH = srcBGR.rows;
    const int srcW = srcBGR.cols;

    r = std::min((float)mInW / (float)srcW, (float)mInH / (float)srcH);
    newW = (int)std::round(srcW * r);
    newH = (int)std::round(srcH * r);

    dw = mInW - newW;
    dh = mInH - newH;

    cv::Mat resized;
    cv::resize(srcBGR, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);

    int top    = dh / 2;
    int bottom = dh - top;
    int left   = dw / 2;
    int right  = dw - left;

    cv::copyMakeBorder(resized, dstBGR, top, bottom, left, right,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
}

float Y11SegONNXRuntime::IoU(const Det& a, const Det& b)
{
    float xx1 = std::max(a.x1, b.x1);
    float yy1 = std::max(a.y1, b.y1);
    float xx2 = std::min(a.x2, b.x2);
    float yy2 = std::min(a.y2, b.y2);

    float w = std::max(0.f, xx2 - xx1);
    float h = std::max(0.f, yy2 - yy1);
    float inter = w * h;

    float areaA = std::max(0.f, a.x2 - a.x1) * std::max(0.f, a.y2 - a.y1);
    float areaB = std::max(0.f, b.x2 - b.x1) * std::max(0.f, b.y2 - b.y1);
    float uni = areaA + areaB - inter;
    if (uni <= 1e-6f) return 0.f;
    return inter / uni;
}

std::vector<int> Y11SegONNXRuntime::NMS(const std::vector<Det>& dets, float iou_thres)
{
    std::vector<int> idxs(dets.size());
    std::iota(idxs.begin(), idxs.end(), 0);

    std::sort(idxs.begin(), idxs.end(), [&](int i, int j) {
        return dets[i].score > dets[j].score;
    });

    std::vector<int> keep;
    std::vector<char> removed(dets.size(), 0);

    for (size_t _i = 0; _i < idxs.size(); ++_i) {
        int i = idxs[_i];
        if (removed[i]) continue;
        keep.push_back(i);

        for (size_t _j = _i + 1; _j < idxs.size(); ++_j) {
            int j = idxs[_j];
            if (removed[j]) continue;
            if (IoU(dets[i], dets[j]) > iou_thres)
                removed[j] = 1;
        }
    }
    return keep;
}

cv::Mat Y11SegONNXRuntime::InferDummy(const cv::Mat& imBGR)
{
    if (!mOk || imBGR.empty()) {
        return cv::Mat();
    }

    float r;
    int dw, dh, newW, newH;
    cv::Mat lbBGR;
    LetterboxBGR(imBGR, lbBGR, r, dw, dh, newW, newH);

    cv::Mat rgb;
    cv::cvtColor(lbBGR, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0);

    std::vector<float> input(1 * 3 * mInH * mInW);
    int idx = 0;
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < mInH; ++y) {
            const float* p = rgb.ptr<float>(y);
            for (int x = 0; x < mInW; ++x) {
                input[idx++] = p[x * 3 + c];
            }
        }
    }

    std::array<int64_t, 4> inShape{1, 3, mInH, mInW};
    Ort::Value inTensor = Ort::Value::CreateTensor<float>(
        mMemInfo, input.data(), input.size(), inShape.data(), inShape.size()
    );

    try {
        auto outs = mpSession->Run(Ort::RunOptions{nullptr},
                                   mInputNames.data(), &inTensor, 1,
                                   mOutputNames.data(), mOutputNames.size());
        (void)outs;
    }
    catch (const Ort::Exception& e) {
        std::cerr << "[Y11SegONNX] InferDummy Run failed: " << e.what() << std::endl;
    }

    return cv::Mat(imBGR.rows, imBGR.cols, CV_8UC1, cv::Scalar(255));
}

cv::Mat Y11SegONNXRuntime::InferMask(const cv::Mat& imBGR)
{
    if (!mOk || imBGR.empty()) {
        return cv::Mat();
    }

    const int H = imBGR.rows;
    const int W = imBGR.cols;

    float r;
    int dw, dh, newW, newH;
    cv::Mat lbBGR;
    LetterboxBGR(imBGR, lbBGR, r, dw, dh, newW, newH);

    cv::Mat rgb;
    cv::cvtColor(lbBGR, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0);

    std::vector<float> input(1 * 3 * mInH * mInW);
    int idx = 0;
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < mInH; ++y) {
            const float* p = rgb.ptr<float>(y);
            for (int x = 0; x < mInW; ++x) {
                input[idx++] = p[x * 3 + c];
            }
        }
    }

    std::array<int64_t, 4> inShape{1, 3, mInH, mInW};
    Ort::Value inTensor = Ort::Value::CreateTensor<float>(
        mMemInfo, input.data(), input.size(), inShape.data(), inShape.size()
    );

    std::vector<Ort::Value> outs;
    try {
        outs = mpSession->Run(Ort::RunOptions{nullptr},
                              mInputNames.data(), &inTensor, 1,
                              mOutputNames.data(), mOutputNames.size());
    }
    catch (const Ort::Exception& e) {
        std::cerr << "[Y11SegONNX] Run failed: " << e.what() << std::endl;
        return cv::Mat(H, W, CV_8UC1, cv::Scalar(255));
    }

    if (outs.size() < 2) {
        return cv::Mat(H, W, CV_8UC1, cv::Scalar(255));
    }

    Ort::Value& detVal = outs[0];
    Ort::Value& proVal = outs[1];

    auto detShape = detVal.GetTensorTypeAndShapeInfo().GetShape(); // [1,300,38]
    auto proShape = proVal.GetTensorTypeAndShapeInfo().GetShape(); // [1,32,80,80]

    if (detShape.size() != 3 || proShape.size() != 4) {
        std::cerr << "[Y11SegONNX] unexpected shapes." << std::endl;
        return cv::Mat(H, W, CV_8UC1, cv::Scalar(255));
    }

    const int numDet = (int)detShape[1]; // 300
    const int detDim = (int)detShape[2]; // 38
    const int Cp     = (int)proShape[1]; // 32
    const int Hm     = (int)proShape[2]; // 80
    const int Wm     = (int)proShape[3]; // 80

    if (detDim != 38 || Cp != 32) {
        std::cerr << "[Y11SegONNX] unexpected YOLO26 output shape: detDim="
                  << detDim << " Cp=" << Cp << std::endl;
        return cv::Mat(H, W, CV_8UC1, cv::Scalar(255));
    }

    float* detPtr = detVal.GetTensorMutableData<float>();
    float* proPtr = proVal.GetTensorMutableData<float>();

    cv::Mat detMat(numDet, detDim, CV_32F, (void*)detPtr);

    std::vector<Det> dets;
    dets.reserve(numDet);

    for (int i = 0; i < numDet; ++i) {
        const float* row = detMat.ptr<float>(i);

        float x1 = row[0];
        float y1 = row[1];
        float x2 = row[2];
        float y2 = row[3];
        float score = row[4];
        int cls_id = (int)std::round(row[5]);

        bool is_dyn_cls = false;
        for (int cid : mDynClassIds) {
            if (cls_id == cid) {
                is_dyn_cls = true;
                break;
            }
        }
        if (!is_dyn_cls) continue;

        if (score < mConfThres) continue;

        x1 = clampf(x1, 0.f, (float)mInW - 1.f);
        y1 = clampf(y1, 0.f, (float)mInH - 1.f);
        x2 = clampf(x2, 0.f, (float)mInW - 1.f);
        y2 = clampf(y2, 0.f, (float)mInH - 1.f);

        if (x2 <= x1 || y2 <= y1) continue;

        Det d;
        d.x1 = x1;
        d.y1 = y1;
        d.x2 = x2;
        d.y2 = y2;
        d.score = score;
        d.cls_id = cls_id;
        d.coef.resize(mMaskDim);

        for (int k = 0; k < mMaskDim; ++k) {
            d.coef[k] = row[6 + k];
        }

        dets.push_back(std::move(d));
    }

    if (dets.empty()) {
        return cv::Mat(H, W, CV_8UC1, cv::Scalar(255));
    }

    auto keepIdx = NMS(dets, mIouThres);

    const int HWm = Hm * Wm;
    cv::Mat protoMat(Cp, HWm, CV_32F, (void*)proPtr);

    cv::Mat globalMask(H, W, CV_8UC1, cv::Scalar(255));

    int top  = dh / 2;
    int left = dw / 2;
    cv::Rect unpadRoi(left, top, newW, newH);
    unpadRoi &= cv::Rect(0, 0, mInW, mInH);

    for (int idxk : keepIdx) {
        const Det& d = dets[idxk];

        cv::Mat coefMat(1, Cp, CV_32F, (void*)d.coef.data());

        cv::Mat maskLogits;
        cv::gemm(coefMat, protoMat, 1.0, cv::Mat(), 0.0, maskLogits);

        cv::Mat neg;
        cv::multiply(maskLogits, cv::Scalar(-1.0), neg);
        cv::Mat expv;
        cv::exp(neg, expv);
        cv::Mat maskProb = 1.0 / (1.0 + expv);

        cv::Mat mask80 = maskProb.reshape(1, Hm);

        cv::Mat mask320;
        cv::resize(mask80, mask320, cv::Size(mInW, mInH), 0, 0, cv::INTER_LINEAR);

        cv::Mat cropped = cv::Mat::zeros(mask320.size(), CV_32F);
        cv::Rect box((int)std::floor(d.x1),
                     (int)std::floor(d.y1),
                     (int)std::ceil(d.x2 - d.x1),
                     (int)std::ceil(d.y2 - d.y1));
        box &= cv::Rect(0, 0, mInW, mInH);
        if (box.width > 0 && box.height > 0) {
            mask320(box).copyTo(cropped(box));
        }
        mask320 = cropped;

        cv::Mat unpad = mask320(unpadRoi);

        cv::Mat maskOri;
        cv::resize(unpad, maskOri, cv::Size(W, H), 0, 0, cv::INTER_LINEAR);

        cv::Mat dyn255;
        cv::threshold(maskOri, dyn255, 0.5, 255, cv::THRESH_BINARY);
        dyn255.convertTo(dyn255, CV_8U);

        cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
        cv::morphologyEx(dyn255, dyn255, cv::MORPH_CLOSE, k, cv::Point(-1, -1), 1);
        cv::dilate(dyn255, dyn255, k, cv::Point(-1, -1), 1);

        for (int y = 0; y < H; ++y) {
            const uchar* p = dyn255.ptr<uchar>(y);
            uchar* g = globalMask.ptr<uchar>(y);
            for (int x = 0; x < W; ++x) {
                if (p[x] > 0) g[x] = 0;
            }
        }
    }

    return globalMask;
}

} // namespace ORB_SLAM3
