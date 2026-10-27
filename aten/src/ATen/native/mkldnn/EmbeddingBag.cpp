#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/TensorOperators.h>
#include <ATen/TensorSubclassLikeUtils.h>
#include <ATen/TensorUtils.h>
#include <ATen/core/Tensor.h>
#include <ATen/Config.h>
#include <ATen/native/EmbeddingBag.h>

#include <iostream>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/empty.h>
#include <ATen/ops/_to_dense_native.h>
#include <ATen/ops/embedding_bag_native.h>
#include <ATen/ops/_embedding_bag_native.h>
#include <ATen/ops/_embedding_bag_forward_only_native.h>
#endif


#if AT_MKLDNN_ENABLED()
#include <ATen/native/mkldnn/MKLDNNCommon.h>
#include <ATen/native/mkldnn/Utils.h>
#include <ideep.hpp>

namespace at::native {

std::tuple<Tensor, Tensor, Tensor, Tensor>
_mkldnn_embedding_bag_forward_only_cpu(const Tensor &weight, const Tensor &indices,
                     const Tensor &offsets, const bool scale_grad_by_freq,
                     const int64_t mode, bool sparse,
                     const std::optional<Tensor>& per_sample_weights_opt,
                     bool include_last_offset, int64_t padding_idx) {

    //TORCH_CHECK(false, "mkldnn_embedding_bag: debug error");

    //const Tensor dense_weight = mkldnn_to_dense(weight);

    //check_arguments(dense_weight, indices, offsets, mode, per_sample_weights_opt, include_last_offset);
    check_arguments(weight, indices, offsets, mode, per_sample_weights_opt, include_last_offset);

  int64_t num_bags = include_last_offset ? offsets.size(0) - 1 : offsets.size(0);
  //Tensor output = at::empty({num_bags, dense_weight.sizes()[1]}, dense_weight.options());
  Tensor output = at::empty({num_bags, weight.sizes()[1]}, weight.options());

  // itensor_view_from_dense does not support int64 (kLong); convert to int32.
  const Tensor indices_i32 = indices.to(at::kInt);
  const Tensor offsets_i32 = offsets.to(at::kInt);

  //ideep::tensor ideep_weight = itensor_view_from_dense(dense_weight);
  ideep::tensor ideep_weight = itensor_view_from_dense(weight);
  ideep::tensor ideep_indices, ideep_offsets;
  ideep_indices.init({(int)indices_i32.numel()}, ideep::tensor::data_type::s32,
                     indices_i32.data_ptr<int32_t>());
  ideep_offsets.init({(int)offsets_i32.numel()}, ideep::tensor::data_type::s32,
                     offsets_i32.data_ptr<int32_t>());
  ideep::tensor ideep_output = itensor_view_from_dense(output);


  ideep::embag::compute(ideep_weight, ideep_indices, ideep_offsets, ideep_output,
                        mode, sparse, include_last_offset, padding_idx);

  // Previous CPU fallback path:
  // Tensor offset2bag = at::empty({0}, offsets.options());
  // make_offset2bag_out(offset2bag, output, dense_weight, indices, offsets, mode, per_sample_weights_opt, padding_idx);
  // Tensor bag_size = at::empty(offsets.sizes(), offsets.options());
  // make_bag_size_out(bag_size, offsets, indices, mode, include_last_offset, /*requires_grad=*/false);
  // Tensor max_indices = at::empty(bag_size.sizes(), offsets.options());
  // make_max_indices_out(max_indices, dense_weight, indices, offsets, bag_size, mode, include_last_offset);
  // _embedding_bag_cpu_impl_out(output, offset2bag, bag_size, &max_indices,
  //     dense_weight, indices, offsets, mode, per_sample_weights_opt,
  //     include_last_offset, padding_idx);

  Tensor offset2bag = at::empty({0}, offsets.options());
  Tensor bag_size = at::empty(offsets.sizes(), offsets.options());
  Tensor max_indices = at::empty(bag_size.sizes(), offsets.options());

  return std::make_tuple(std::move(output), std::move(offset2bag), std::move(bag_size), std::move(max_indices));
}

std::tuple<Tensor, Tensor, Tensor, Tensor>
_mkldnn_embedding_bag_cpu(const Tensor &weight, const Tensor &indices,
                     const Tensor &offsets, const bool scale_grad_by_freq,
                     const int64_t mode, bool sparse,
                     const std::optional<Tensor>& per_sample_weights_opt,
                     bool include_last_offset, int64_t padding_idx_opt) {

  TORCH_CHECK(false, "mkldnn_embedding_bag: not yet implemented");
}

} // namespace at::native

#else
namespace at::native {

std::tuple<Tensor, Tensor, Tensor, Tensor>
_mkldnn_embedding_bag_forward_only_cpu(const Tensor &weight, const Tensor &indices,
                     const Tensor &offsets, const bool scale_grad_by_freq,
                     const int64_t mode, bool sparse,
                     const std::optional<Tensor>& per_sample_weights_opt,
                     bool include_last_offset, int64_t padding_idx) {
  TORCH_CHECK(false, "mkldnn_embedding_bag: ATen not compiled with MKLDNN support");
}

std::tuple<Tensor, Tensor, Tensor, Tensor>
_mkldnn_embedding_bag_cpu(const Tensor &weight, const Tensor &indices,
                     const Tensor &offsets, const bool scale_grad_by_freq,
                     const int64_t mode, bool sparse,
                     const std::optional<Tensor>& per_sample_weights_opt,
                     bool include_last_offset, int64_t padding_idx) {
  TORCH_CHECK(false, "mkldnn_embedding_bag: ATen not compiled with MKLDNN support");
}

} // namespace at::native
#endif // AT_MKLDNN_ENABLED()
