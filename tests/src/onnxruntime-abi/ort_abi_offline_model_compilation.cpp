// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include "ort_helper.h"
#include "test_paths.h"

///////////////////////////////////////////////////////////////////////
struct ort_abi_offline_compile_model
    : public ::testing::Test,
      public testing::WithParamInterface<std::tuple<OrtHardwareDeviceType, uint32_t, embed_mode_t> > {
  static constexpr const char* registration_name_ = "OpenVINOExecutionProvider.virtual";

#ifdef WIN32
  const std::filesystem::path default_abi_ep_library_path_ = "onnxruntime_providers_openvino_plugin.dll";
#else
  const std::filesystem::path default_abi_ep_library_path_ = "libonnxruntime_providers_openvino_plugin.so";
#endif

  ///////////////////////////////////////////////////////////////////////
  void SetUp() override {
    fs::remove_all(ovep_tests::GetProcessTempDir());
    fs::create_directories(ovep_tests::GetProcessTempDir());

    env_.RegisterExecutionProviderLibrary(registration_name_, default_abi_ep_library_path_.native().c_str());
  }

  ///////////////////////////////////////////////////////////////////////
  void TearDown() override {
    env_.UnregisterExecutionProviderLibrary(registration_name_);
    fs::remove_all(ovep_tests::GetProcessTempDir());
  }
};

///////////////////////////////////////////////////////////////////////////
TEST_P(ort_abi_offline_compile_model, run) {
  const auto& device_type = std::get<0>(GetParam());
  const auto& device_id = std::get<1>(GetParam());
  const auto& embed_mode = std::get<2>(GetParam());

  std::vector<Ort::ConstEpDevice> ep_devices;
  for (const auto& device : env_.GetEpDevices()) {
    if (std::strcmp(device.EpName(), "OpenVINOExecutionProvider") != 0) {
      continue;
    }

    const auto& device_metadata_kv_pairs = device.Device().Metadata().GetKeyValuePairs();
    if (device_metadata_kv_pairs.find(kOrtHardwareDevice_MetadataKey_IsVirtual) ==
            device_metadata_kv_pairs.end() ||
        device_metadata_kv_pairs.at(kOrtHardwareDevice_MetadataKey_IsVirtual) != "1") {
      continue;
    }

    if (device.Device().Type() == device_type && device.Device().DeviceId() == device_id) {
      ep_devices.push_back(device);
    }
  }

  EXPECT_EQ(ep_devices.size(), 1) << " Expected to find exactly one matching EP device";

  const auto input_model_path = fs::path("testdata") / "mul_1.onnx";
  const auto output_model_path = ovep_tests::GetProcessTempDir() / "mul_1.onnx";

  Ort::SessionOptions session_options{};
  std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(env_, ep_devices, ep_options);

  Ort::ModelCompilationOptions compile_options(env_, session_options);
  compile_options.SetEpContextEmbedMode(embed_mode == embed_mode_t::on);
  compile_options.SetInputModelPath(input_model_path.native().c_str());
  compile_options.SetOutputModelPath(output_model_path.native().c_str());

  Ort::CompileModel(env_, compile_options);

  EXPECT_TRUE(fs::exists(output_model_path));

  if (embed_mode == embed_mode_t::off) {
    auto blob_found = [&]() {
      for (const auto& itr : fs::directory_iterator(ovep_tests::GetProcessTempDir())) {
        if (fs::is_regular_file(itr.path()) && itr.path().extension().string() == ".bin") {
          return true;
        }
      }

      return false;
    };

    EXPECT_TRUE(blob_found());
  }
}

///////////////////////////////////////////////////////////////////////////
// Device-less GPU compilation, split over two processes like its real use:
//
//   1. No GPU access needed. Compiles for the GPU described by the env config entries:
//        set OVEP_TESTS_ALLOW_VIRTUAL_DEVICES=1
//        set OVEP_TESTS_GPU_DEVICE_ID=<hex PCI device id>
//        set OVEP_TESTS_GPU_DEVICE_DESCRIPTOR_FILE=<file with CURRENT_DEVICE_DESCRIPTOR>
//        set OVEP_TESTS_GPU_OFFLINE_MODEL=<output .onnx>
//        ovep_tests.exe --gtest_filter=ort_abi_offline_gpu.compile
//   2. On the machine with the GPU. Loads the EPContext model with kernel compilation and
//      CPU implementations disallowed, and runs it:
//        set OVEP_TESTS_GPU_OFFLINE_MODEL=<same .onnx>
//        ovep_tests.exe --gtest_filter=ort_abi_offline_gpu.run
struct ort_abi_offline_gpu : public ::testing::Test {
  static constexpr const char* registration_name_ = "OpenVINOExecutionProvider.offline_gpu";
#ifdef WIN32
  const std::filesystem::path ep_library_path_ = "onnxruntime_providers_openvino_plugin.dll";
#else
  const std::filesystem::path ep_library_path_ = "libonnxruntime_providers_openvino_plugin.so";
#endif

  void SetUp() override {
    auto model = ovep_tests::get_environment_variable("OVEP_TESTS_GPU_OFFLINE_MODEL");
    if (!model) {
      GTEST_SKIP() << "OVEP_TESTS_GPU_OFFLINE_MODEL is not set";
    }
    model_path_ = *model;
    env_.RegisterExecutionProviderLibrary(registration_name_, ep_library_path_.native().c_str());
    registered_ = true;
  }

  void TearDown() override {
    if (registered_) {
      env_.UnregisterExecutionProviderLibrary(registration_name_);
    }
  }

  std::vector<Ort::ConstEpDevice> GpuDevices(bool is_virtual) {
    std::vector<Ort::ConstEpDevice> gpu_devices;
    for (const auto& device : env_.GetEpDevices()) {
      if (std::strcmp(device.EpName(), "OpenVINOExecutionProvider") != 0 ||
          device.Device().Type() != OrtHardwareDeviceType_GPU) {
        continue;
      }
      const auto metadata = device.Device().Metadata().GetKeyValuePairs();
      const auto itr = metadata.find(kOrtHardwareDevice_MetadataKey_IsVirtual);
      if ((itr != metadata.end() && itr->second == "1") == is_virtual) {
        gpu_devices.push_back(device);
      }
    }
    return gpu_devices;
  }

  fs::path model_path_;
  bool registered_ = false;
};

///////////////////////////////////////////////////////////////////////////
TEST_F(ort_abi_offline_gpu, compile) {
  auto ep_devices = GpuDevices(/*is_virtual=*/true);
  ASSERT_EQ(ep_devices.size(), 1) << "Expected exactly one virtual GPU EP device";

  Ort::SessionOptions session_options{};
  session_options.AddConfigEntry(
      "ep.openvinoexecutionprovider.load_config",
      R"({"GPU": {"EXECUTION_MODE_HINT": "ACCURACY", "INFERENCE_PRECISION_HINT": "dynamic", "GPU_DISALLOW_CPU_IMPL": "YES"}})");
  session_options.AppendExecutionProvider_V2(env_, ep_devices, std::unordered_map<std::string, std::string>{});

  const auto input_model_path = fs::path("testdata") / "mul_1.onnx";
  Ort::ModelCompilationOptions compile_options(env_, session_options);
  compile_options.SetEpContextEmbedMode(true);
  compile_options.SetInputModelPath(input_model_path.native().c_str());
  compile_options.SetOutputModelPath(model_path_.native().c_str());

  Ort::CompileModel(env_, compile_options);

  EXPECT_TRUE(fs::exists(model_path_));
#ifdef WIN32
  // Compiling for a described device must not bring up a GPU runtime.
  EXPECT_EQ(GetModuleHandleA("OpenCL.dll"), nullptr);
  EXPECT_EQ(GetModuleHandleA("ze_loader.dll"), nullptr);
#endif
}

///////////////////////////////////////////////////////////////////////////
TEST_F(ort_abi_offline_gpu, run) {
  auto ep_devices = GpuDevices(/*is_virtual=*/false);
  ASSERT_GE(ep_devices.size(), 1) << "Expected a physical GPU EP device";
  ep_devices.resize(1);

  Ort::SessionOptions session_options{};
  session_options.AddConfigEntry(
      "ep.openvinoexecutionprovider.load_config",
      R"({"GPU": {"EXECUTION_MODE_HINT": "ACCURACY", "INFERENCE_PRECISION_HINT": "dynamic",
                  "GPU_DISALLOW_RUNTIME_COMPILATION": "YES", "GPU_DISALLOW_CPU_IMPL": "YES"}})");
  session_options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
  session_options.AppendExecutionProvider_V2(env_, ep_devices, std::unordered_map<std::string, std::string>{});

  Ort::Session session(env_, model_path_.native().c_str(), session_options);

  Ort::AllocatorWithDefaultOptions allocator;
  ASSERT_EQ(session.GetInputCount(), 1u);
  const auto input_name = session.GetInputNameAllocated(0, allocator);
  const auto output_name = session.GetOutputNameAllocated(0, allocator);
  auto shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  size_t element_count = 1;
  for (auto& dim : shape) {
    dim = dim > 0 ? dim : 1;
    element_count *= static_cast<size_t>(dim);
  }

  std::vector<float> input(element_count, 1.0f);
  auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  auto input_tensor = Ort::Value::CreateTensor<float>(memory_info, input.data(), input.size(), shape.data(), shape.size());

  const char* input_names[] = {input_name.get()};
  const char* output_names[] = {output_name.get()};
  auto outputs = session.Run(Ort::RunOptions{}, input_names, &input_tensor, 1, output_names, 1);

  ASSERT_EQ(outputs.size(), 1u);
  const float* output = outputs[0].GetTensorData<float>();
  const size_t output_count = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
  ASSERT_GT(output_count, 0u);
  // mul_1.onnx multiplies its input by the constant [1, 2, 3, 4, 5, 6].
  for (size_t i = 0; i < output_count; ++i) {
    EXPECT_FLOAT_EQ(output[i], static_cast<float>(i % 6 + 1)) << "at index " << i;
  }
}

///////////////////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(
    ort_abi_offline_model_compilation,
    ort_abi_offline_compile_model,
    testing::Combine(
        testing::Values(OrtHardwareDeviceType_NPU),
        testing::Values(0x643E, 0xB03E, 0xFD3E, 0xD71D),
        testing::Values(embed_mode_t::on, embed_mode_t::off)),
    [](const testing::TestParamInfo<ort_abi_offline_compile_model::ParamType>& info) {
      return "device_id_" + std::to_string(std::get<1>(info.param)) + "_embed_" +
             to_string(std::get<2>(info.param));
    });
