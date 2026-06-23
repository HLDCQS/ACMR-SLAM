/**
* This file is part of ORB-SLAM3
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez,
* José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
* Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós,
* University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify it under the
* terms of the GNU General Public License as published by the Free Software Foundation,
* either version 3 of the License, or (at your option) any later version.
*
* ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
* without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
* See the GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License along with ORB-SLAM3.
* If not, see <http://www.gnu.org/licenses/>.
*/

#include <iostream>
#include <algorithm>
#include <fstream>
#include <chrono>

#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <System.h>

using namespace std;

void LoadImages(const string &strAssociationFilename,
                vector<string> &vstrImageFilenamesRGB,
                vector<string> &vstrImageFilenamesD,
                vector<double> &vTimestamps);

int main(int argc, char **argv)
{
    if (argc < 5 || argc > 6)
    {
        cerr << endl
             << "Usage: ./rgbd_tum path_to_vocabulary path_to_settings path_to_sequence path_to_association [path_to_mask_dir]"
             << endl;
        return 1;
    }

    // Retrieve paths to images
    vector<string> vstrImageFilenamesRGB;
    vector<string> vstrImageFilenamesD;
    vector<double> vTimestamps;
    const string strAssociationFilename = string(argv[4]);
    LoadImages(strAssociationFilename, vstrImageFilenamesRGB, vstrImageFilenamesD, vTimestamps);

    // Optional mask dir
    const string mask_dir = (argc == 6) ? string(argv[5]) : string();

    // Check consistency
    const int nImages = static_cast<int>(vstrImageFilenamesRGB.size());
    if (vstrImageFilenamesRGB.empty())
    {
        cerr << endl << "No images found in provided path." << endl;
        return 1;
    }
    if (vstrImageFilenamesD.size() != vstrImageFilenamesRGB.size())
    {
        cerr << endl << "Different number of images for rgb and depth." << endl;
        return 1;
    }

    // Create SLAM
    ORB_SLAM3::System SLAM(argv[1], argv[2], ORB_SLAM3::System::RGBD, true);
    const float imageScale = SLAM.GetImageScale();

    vector<float> vTimesTrack(nImages);

    cout << endl << "-------" << endl;
    cout << "Start processing sequence ..." << endl;
    cout << "Images in the sequence: " << nImages << endl << endl;

    cv::Mat imRGB, imD, imMask;
    for (int ni = 0; ni < nImages; ni++)
    {
        // Read RGB & depth
        const string rgb_path = string(argv[3]) + "/" + vstrImageFilenamesRGB[ni];
        const string dep_path = string(argv[3]) + "/" + vstrImageFilenamesD[ni];
        imRGB = cv::imread(rgb_path, cv::IMREAD_UNCHANGED);
        imD   = cv::imread(dep_path,  cv::IMREAD_UNCHANGED);
        const double tframe = vTimestamps[ni];

        if (imRGB.empty())
        {
            cerr << endl << "Failed to load image at: " << rgb_path << endl;
            return 1;
        }

        // Optional: read mask with same filename as RGB under mask_dir
        imMask.release();
        if (!mask_dir.empty())
        {
            // Use same filename (including extension) under mask_dir
            // Example: rgb/1341845820.751833.png -> <mask_dir>/1341845820.751833.png
            const string &rel_rgb = vstrImageFilenamesRGB[ni];
            const size_t pos = rel_rgb.find_last_of("/\\");
            const string base = (pos == string::npos) ? rel_rgb : rel_rgb.substr(pos + 1);
            const string mask_path = mask_dir + "/" + base;
            imMask = cv::imread(mask_path, cv::IMREAD_GRAYSCALE);

            // If your masks are named "<stem>_mask.png", switch to:
            // string stem = base; auto dot = stem.find_last_of('.');
            // if(dot != string::npos) stem = stem.substr(0, dot);
            // imMask = cv::imread(mask_dir + "/" + stem + "_mask.png", cv::IMREAD_GRAYSCALE);
        }

        // Scale RGB/Depth (as original)
        if (imageScale != 1.f)
        {
            const int width  = static_cast<int>(imRGB.cols * imageScale);
            const int height = static_cast<int>(imRGB.rows * imageScale);
            cv::resize(imRGB, imRGB, cv::Size(width, height));
            cv::resize(imD,   imD,   cv::Size(width, height));
        }

        // Align mask to RGB, nearest only, binarize to {0,255}
        if (!imMask.empty())
        {
            if (imMask.size() != imRGB.size())
                cv::resize(imMask, imMask, imRGB.size(), 0, 0, cv::INTER_NEAREST);
            cv::threshold(imMask, imMask, 127, 255, cv::THRESH_BINARY);
        }

#ifdef COMPILEDWITHC11
        std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
#else
        std::chrono::monotonic_clock::time_point t1 = std::chrono::monotonic_clock::now();
#endif

        // Call SLAM
        if (imMask.empty())
            SLAM.TrackRGBD(imRGB, imD, tframe);
        else
            SLAM.TrackRGBD(imRGB, imD, tframe, imMask);

#ifdef COMPILEDWITHC11
        std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
#else
        std::chrono::monotonic_clock::time_point t2 = std::chrono::monotonic_clock::now();
#endif

        const double ttrack = std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1).count();
        vTimesTrack[ni] = static_cast<float>(ttrack);

        // FPS pacing
        double T = 0;
        if (ni < nImages - 1) T = vTimestamps[ni + 1] - tframe;
        else if (ni > 0)      T = tframe - vTimestamps[ni - 1];
        if (ttrack < T) usleep(static_cast<useconds_t>((T - ttrack) * 1e6));
    }

    SLAM.Shutdown();

    sort(vTimesTrack.begin(), vTimesTrack.end());
    float totaltime = 0.f;
    for (int ni = 0; ni < nImages; ni++) totaltime += vTimesTrack[ni];

    cout << "-------" << endl << endl;
    cout << "median tracking time: "  << vTimesTrack[nImages/2] << endl;
    cout << "mean tracking time: "    << totaltime / nImages   << endl;

    SLAM.SaveTrajectoryTUM("CameraTrajectory.txt");
    SLAM.SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");
    return 0;
}

void LoadImages(const string &strAssociationFilename,
                vector<string> &vstrImageFilenamesRGB,
                vector<string> &vstrImageFilenamesD,
                vector<double> &vTimestamps)
{
    ifstream fAssociation(strAssociationFilename.c_str());
    while (!fAssociation.eof())
    {
        string s; getline(fAssociation, s);
        if (!s.empty())
        {
            stringstream ss; ss << s;
            double t; string sRGB, sD;
            ss >> t; vTimestamps.push_back(t);
            ss >> sRGB; vstrImageFilenamesRGB.push_back(sRGB);
            ss >> t;   // depth timestamp (ignored)
            ss >> sD;  vstrImageFilenamesD.push_back(sD);
        }
    }
}

